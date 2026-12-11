"""Original work-order extraction corpus and strict, offline task scoring."""
from decimal import Context, Decimal, DecimalException, localcontext
import json
from pathlib import Path
import random
import re

import torch

from .config import bad_constant, read_json, unique_pairs
from .evidence import json_write, sha256

FIELDS = ("id", "optimizer", "lr", "steps", "rel_l2")
OPTIMIZERS = {"adam", "adamw", "sgd"}
SPLIT_FAMILIES = {"train": range(0, 6), "validation": range(6, 8), "test": range(8, 10)}
SCORE_SCHEMA_VERSION = 2
MAX_PREDICTION_CHARS = 16_384
MAX_JSON_DEPTH = 32
MAX_NUMERIC_CHARS = 96
MAX_INTEGER = 10**12
NUMERIC_FIELDS = {"lr", "rel_l2"}
INVALID_NUMBER = object()
FACT_CONTEXT = Context(prec=96, Emin=-96, Emax=96)
FACT_TOLERANCE = Decimal("1e-9")

EN = (
    "Record {rid}. Optimizer {opt}; learning rate {lr}; steps {steps}; relative L2 {err}.",
    "Runner note: relative L2 {err}; report {rid}, {steps} updates, lr {lr}, optimizer {opt}.",
    "Batch {rid} | updates={steps} | optimizer={opt} | relative error L2={err} | step size={lr}.",
    "Learning rate {lr}, relative L2 {err}. For run {rid}, the optimizer was {opt} and steps were {steps}.",
    "ID: {rid}\nOptimizer: {opt}\nLR: {lr}\nSteps: {steps}\nRel L2: {err}",
    "Next job uses {opt} at LR {lr}. Measurements for {rid}: L2 relative error {err}, step count {steps}.",
    "Settings for {rid}: steps {steps}, step size {lr}, method {opt}. Final relative L2 error {err}.",
    "Rel-L2={err} / LR={lr} / run={rid} / step-count={steps} / optimizer={opt}.",
    "Measured relative L2 error {err}. The {rid} work order has solver {opt}, LR {lr}, and {steps} iterations.",
    "Readback for {rid}:\nUpdates {steps}; relative L2 {err}.\nOptimization method {opt}; learning rate {lr}.",
)
ZH = (
    "记录{rid}。优化器{opt}，学习率{lr}，训练步数{steps}，相对L2误差{err}。",
    "实验记录：相对L2={err}。编号{rid}共更新{steps}步，学习率{lr}，优化器{opt}。",
    "批次{rid}｜步数{steps}｜优化器{opt}｜相对L2{err}｜学习率{lr}。",
    "学习率是{lr}，相对L2是{err}。{rid}使用{opt}，实际步数{steps}。",
    "编号：{rid}\n优化器：{opt}\n学习率：{lr}\n步数：{steps}\n相对L2：{err}",
    "优化配置为{opt}，学习率{lr}。{rid}记录的相对L2误差为{err}，步数{steps}。",
    "任务{rid}配置：迭代{steps}，步长{lr}，方法{opt}。最终相对L2误差{err}。",
    "相对L2={err} / 学习率={lr} / 实验={rid} / 步数={steps} / 优化器={opt}。",
    "实测相对L2误差{err}。工单{rid}：方法{opt}，学习率{lr}，迭代{steps}次。",
    "复核结果{rid}：\n总更新步数{steps}，相对L2误差{err}。\n优化器{opt}，学习率{lr}。",
)
INSTRUCTION = {
    "en": "Extract id, optimizer, lr, steps, rel_l2 as one JSON object. Use null for missing values. Return JSON only.",
    "zh": "抽取实验编号 id、优化器 optimizer、学习率 lr、步数 steps 和相对 L2 误差 rel_l2。缺失值填 null。仅输出一个 JSON 对象。",
}


def work_orders(public: Path, teacher: Path, seed=2028, language="en", per_family=48):
    if language not in INSTRUCTION:
        raise ValueError("unknown task language")
    if public.exists() or teacher.exists():
        raise FileExistsError("task data directories already exist")
    rng = random.Random(seed)
    ids = iter(rng.sample(range(10000, 99000), 10 * per_family))
    templates = EN if language == "en" else ZH
    none = "unreported" if language == "en" else "未记录"
    public.mkdir(parents=True, exist_ok=False)
    teacher.mkdir(parents=True, exist_ok=False)
    for split, families in SPLIT_FAMILIES.items():
        inputs, truth = [], []
        for family in families:
            for index in range(per_family):
                rid = f"R{next(ids)}"
                opt = rng.choice(sorted(OPTIMIZERS))
                lr = round(rng.randint(1, 25) * 1e-4, 4)
                steps = rng.choice([rng.randint(40, 999), rng.randint(1000, 5000)])
                err = round(rng.randint(1, 99) * 1e-4, 4)
                missing = (index + family) % 9
                if missing == 1:
                    err = None
                elif missing == 2:
                    lr = None
                elif missing == 3:
                    steps = None
                elif missing == 4:
                    opt = None
                def formatted(value):
                    if value is None:
                        return none
                    return f"{value:.1e}" if index % 3 == 0 else f"{value:.4f}"
                record = templates[family].format(rid=rid, opt=opt or none, lr=formatted(lr),
                                                  steps=steps if steps is not None else none,
                                                  err=formatted(err))
                if index % 4 == 0:
                    record += f" Archive tag {rng.choice(['olive', 'cloud', 'silver'])}." if language == "en" else " 归档标签：待审核。"
                inputs.append({"case_id": rid, "group_id": rid, "family": family, "text": record})
                truth.append({"case_id": rid, "gold": dict(zip(FIELDS, (rid, opt, lr, steps, err)))})
        json_write(public / f"{split}.json", inputs)
        json_write(teacher / f"{split}.json", truth)
    audit = task_isolation(public, teacher)
    manifest = {"schema": "work-order-v1", "seed": seed, "language": language, "per_family": per_family,
                "structure": {s: list(f) for s, f in SPLIT_FAMILIES.items()}, "instruction": INSTRUCTION[language],
                "audit": audit, "inputs_sha256": {s: sha256(public / f"{s}.json") for s in SPLIT_FAMILIES},
                "truth_sha256": {s: sha256(teacher / f"{s}.json") for s in SPLIT_FAMILIES}}
    json_write(public / "manifest.json", manifest)
    return manifest


def task_isolation(inputs, truth):
    seen_ids, seen_text, seen_families = set(), set(), set()
    counts = {}
    for split in SPLIT_FAMILIES:
        rows = read_json(inputs / f"{split}.json")
        trained_targets = read_json(truth / f"{split}.json")
        keys = {r["case_id"] for r in rows}
        texts = {" ".join(r["text"].casefold().split()) for r in rows}
        families = {r["family"] for r in rows}
        if len(keys) != len(rows) or len(texts) != len(rows) or len(rows) != len(trained_targets):
            raise ValueError("duplicate tasks or missing truths")
        if keys != {r["case_id"] for r in trained_targets} or seen_ids & keys or seen_families & families or seen_text & texts:
            raise ValueError("task ID, template family, or normalized prompt leaks across splits")
        seen_ids.update(keys)
        seen_text.update(texts)
        seen_families.update(families)
        counts[split] = {"rows": len(rows), "families": sorted(families)}
    return counts


def pairs(task, truth, split):
    manifest = read_json(task / "manifest.json")
    a, b = task / f"{split}.json", truth / f"{split}.json"
    if sha256(a) != manifest["inputs_sha256"][split] or sha256(b) != manifest["truth_sha256"][split]:
        raise ValueError("task manifest mismatch")
    records, targets = read_json(a), read_json(b)
    gold = {row["case_id"]: row["gold"] for row in targets}
    record_ids = {row["case_id"] for row in records}
    if len(gold) != len(targets) or len(record_ids) != len(records) or record_ids != set(gold):
        raise ValueError("gold and task IDs must match uniquely")
    for case_id, answer in gold.items():
        if validated_gold(answer)["id"] != case_id:
            raise ValueError(f"gold ID does not match task case_id: {case_id}")
    return [(record, gold[record["case_id"]]) for record in records]


def decimal_in_bounds(number):
    if not number.is_finite():
        return False
    parts = number.as_tuple()
    return (len(parts.digits) <= 64 and -64 <= parts.exponent <= 64
            and number.adjusted() <= 12)


def prediction_decimal(literal):
    if len(literal) > MAX_NUMERIC_CHARS:
        return INVALID_NUMBER
    try:
        number = Decimal(literal)
    except DecimalException:
        return INVALID_NUMBER
    return number if decimal_in_bounds(number) else INVALID_NUMBER


def prediction_integer(literal):
    if len(literal) > 14:
        return INVALID_NUMBER
    number = int(literal)
    return number if abs(number) <= MAX_INTEGER else INVALID_NUMBER


def exceeds_depth(text):
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                return True
        elif char in "]}":
            # The JSON decoder decides whether closing delimiters are legal.
            depth = max(0, depth - 1)
    return False


def value_type(field, value):
    if field == "id":
        return isinstance(value, str) and re.fullmatch(r"R[0-9]{5}", value) is not None
    if value is None:
        return True
    if field == "optimizer":
        return isinstance(value, str) and value in OPTIMIZERS
    if field == "steps":
        return type(value) is int and 0 < value <= MAX_INTEGER
    if type(value) not in (Decimal, int):
        return False
    if type(value) is int and abs(value) > MAX_INTEGER:
        return False
    number = Decimal(value)
    return decimal_in_bounds(number) and number >= 0


def validated_gold(expected):
    if type(expected) is not dict or set(expected) != set(FIELDS):
        raise ValueError("gold must contain the five work-order fields")
    canonical = expected.copy()
    for field, value in expected.items():
        # The generated gold file uses ordinary JSON numbers. The shortest
        # decimal rendering preserves the protocol used by the original scorer.
        if field in NUMERIC_FIELDS and type(value) is float:
            canonical[field] = Decimal(str(value))
        if not value_type(field, canonical[field]):
            raise ValueError(f"gold has an invalid {field} value")
    return canonical


def fact_equal(field, actual, expected):
    if not value_type(field, actual):
        return False
    if actual is None or expected is None:
        return actual is expected
    if field in NUMERIC_FIELDS:
        # Admitted operands span at most 77 places. A private context gives
        # exact subtraction without inheriting the caller's decimal settings.
        with localcontext(FACT_CONTEXT):
            return (Decimal(actual) - Decimal(str(expected))).copy_abs() <= FACT_TOLERANCE
    return actual == expected


def score_text(text, expected):
    expected = validated_gold(expected)
    correct = {field: False for field in FIELDS}
    rejected = {"json_valid": False, "schema_valid": False, "strict_success": False,
                "missing_ok": False, "fields": correct}
    if not isinstance(text, str):
        return rejected | {"error_code": "INVALID_TEXT"}
    if len(text) > MAX_PREDICTION_CHARS:
        return rejected | {"error_code": "TEXT_LIMIT"}
    if exceeds_depth(text):
        return rejected | {"error_code": "NESTING_LIMIT"}
    try:
        candidate = json.loads(text, object_pairs_hook=unique_pairs, parse_constant=bad_constant,
                               parse_float=prediction_decimal, parse_int=prediction_integer)
    except RecursionError:
        return rejected | {"error_code": "NESTING_LIMIT"}
    except ValueError:
        return rejected | {"error_code": "INVALID_JSON"}
    schema = type(candidate) is dict and set(candidate) == set(FIELDS)
    number_failure = False
    if type(candidate) is dict:
        number_failure = any(candidate.get(field) is INVALID_NUMBER for field in FIELDS)
        schema = schema and all(value_type(k, candidate[k]) for k in FIELDS)
        for field in correct:
            if field in candidate:
                correct[field] = fact_equal(field, candidate[field], expected[field])
    missing = [key for key, value in expected.items() if value is None]
    success = schema and all(correct.values())
    if number_failure:
        error = "NUMBER_OUT_OF_BOUNDS"
    elif not schema:
        error = "INVALID_SCHEMA"
    else:
        error = None if success else "FACT_MISMATCH"
    return {"json_valid": True, "schema_valid": schema, "strict_success": success,
            "missing_ok": bool(missing) and all(correct[key] for key in missing),
            "fields": correct, "error_code": error}


def score_outputs(rows, labelled):
    truth = {}
    for record, gold in labelled:
        case_id = record["case_id"]
        if case_id in truth or validated_gold(gold)["id"] != case_id:
            raise ValueError(f"gold case_id is invalid or repeated: {case_id}")
        truth[case_id] = (record, gold)
    if len(rows) != len(truth) or {row["case_id"] for row in rows} != set(truth):
        raise ValueError("predictions must cover exactly the frozen test IDs")
    scored = []
    for row in rows:
        record, gold = truth[row["case_id"]]
        entry = score_text(row["text"], gold)
        scored.append({"case_id": row["case_id"], "family": record["family"], "missing": any(v is None for v in gold.values()),
                       "json_valid": entry["json_valid"], "schema_valid": entry["schema_valid"],
                       "strict_success": entry["strict_success"], "missing_ok": entry["missing_ok"],
                       "score_schema_version": SCORE_SCHEMA_VERSION, "error_code": entry["error_code"],
                       **{f"{field}_ok": ok for field, ok in entry["fields"].items()}})
    metrics = {metric: sum(row[metric] for row in scored) for metric in ("json_valid", "schema_valid", "strict_success", "missing_ok")}
    metrics.update(total=len(scored), correct_fields=sum(row[f"{f}_ok"] for row in scored for f in FIELDS),
                   total_fields=len(scored)*len(FIELDS), missing_total=sum(row["missing"] for row in scored),
                   by_family={family: {"success": sum(r["strict_success"] for r in scored if r["family"] == family),
                                       "total": sum(r["family"] == family for r in scored)}
                              for family in sorted({row["family"] for row in scored})})
    return metrics, scored


def label_example(prefix, response, width, pad):
    if len(prefix) < 1 or len(response) < 1 or len(prefix) + len(response) - 1 > width:
        raise ValueError("complete assistant target must fit the predeclared width")
    combined = [*prefix, *response]
    xs = combined[:-1] + [pad] * (width-len(combined)+1)
    y = [-100] * (len(prefix) - 1) + list(response) + [-100] * (width-len(combined)+1)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(y, dtype=torch.long)
