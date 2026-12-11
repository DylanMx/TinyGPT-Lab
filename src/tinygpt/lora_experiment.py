"""E07, same trained checkpoint, same extraction task and same token budget."""
from dataclasses import asdict
from time import perf_counter

from safetensors.torch import save_file
import torch

from .cache import KVCache
from .checkpoint import load_model, model_tensors, restore_weights
from .config import read_json
from .data import BOS, EOS, PAD, encode, identity, load_tokenizer
from .evidence import Run, csv_write, json_write, sha256
from .inference import Sampling, generate
from .lora import adapter_tensors, attach, load_adapter, merge_adapters, save_adapter, tensor_fingerprint
from .sft_loop import fit_sft
from .tasks import INSTRUCTION, label_example, pairs, score_outputs, work_orders
from .training import TrainConfig, measure, seed_all


def prefix_for(tokenizer, record):
    return [BOS, *encode(tokenizer, f"{INSTRUCTION['en']}\n{record['text']}\nJSON:\n")]


def build_training(tokenizer, rows, width):
    import json
    return [
        label_example(prefix_for(tokenizer, row),
                      encode(tokenizer, json.dumps(gold, ensure_ascii=False, separators=(",", ":"))) + [EOS],
                      width, PAD)
        for row, gold in rows
    ]


def forward(model, ids):
    return model(ids, backend="sdpa")


def evaluate(model, token, validation, records, cfg, output):
    raw = []
    for record in records:
        ids = torch.tensor([prefix_for(token, record)], device=cfg["device"])
        cache = KVCache(model, "static", 1, ids.size(1) + cfg["gen_max"])
        if ids.is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        result = generate(model, ids, cfg["gen_max"], Sampling(), backend="sdpa", cache=cache)
        raw.append({"case_id": record["case_id"], "prompt_tokens": ids.size(1), "output_tokens": len(result.token_ids[0]),
                    "token_ids": result.token_ids[0], "text": token.decode(result.token_ids[0], skip_special_tokens=True),
                    "milliseconds": 1000*(perf_counter()-start), "stop_reason": result.stop_reasons[0]})
    json_write(output / "responses.json", raw)
    parsed, scores = score_outputs(raw, validation)
    csv_write(output / "scores.csv", scores)
    return parsed


def e07_cli(args):
    cfg = read_json(args.config)
    base_id = identity(args.data)
    tokenizer = load_tokenizer(args.data / "tokenizer.json", base_id.tokenizer_sha256)
    device = cfg["device"]
    torch.set_num_threads(4)
    base, state = load_model(args.checkpoint, base_id, device=device)
    base.eval()
    base_hash = state["files"]["model.safetensors"]
    if not args.tasks.exists() and not args.truth.exists():
        work_orders(args.tasks, args.truth, cfg["seed"], cfg["language"], cfg["per_family"])
    task_hash = sha256(args.tasks / "manifest.json")
    task_spec = read_json(args.tasks / "manifest.json")
    fit = {split: build_training(tokenizer, pairs(args.tasks, args.truth, split), cfg["width"])
           for split in ("train", "validation")}
    records = read_json(args.tasks / "test.json")
    if sha256(args.tasks / "test.json") != task_spec["inputs_sha256"]["test"]:
        raise ValueError("test task digest mismatch")
    probe = fit["validation"][0][0][:24].unsqueeze(0).to(device)
    with Run(args.run, {"experiment": "E07", **cfg, "checkpoint_sha256": base_hash,
                        "data": asdict(base_id), "task_manifest_sha256": task_hash}) as out:
        args.artifacts.mkdir(parents=True, exist_ok=False)
        train_reports = {}
        evaluated = {"base": base}
        frozen_fingerprint = tensor_fingerprint(base)
        for method in ("full", "lora"):
            target = out / method
            target.mkdir()
            seed_all(cfg["seed"])
            model, _ = load_model(args.checkpoint, base_id, device=device)
            method_dir = args.artifacts / method
            method_dir.mkdir()
            if method == "lora":
                attach(model, cfg["rank"], cfg["alpha"])
                first_adapters = {k: v.clone() for k, v in adapter_tensors(model).items()}
                with torch.inference_mode():
                    init_error = (forward(base, probe) - forward(model.eval(), probe)).abs().max().item()
                if init_error != 0:
                    raise AssertionError("zero B did not preserve base logits")
            train_cfg = TrainConfig(
                cfg["seed"], cfg["updates"], cfg["seconds"], cfg["width"], cfg["microbatch"], cfg["accumulate"],
                cfg["learning_rates"][method], cfg["warmup"], cfg["check_every"], cfg["precision"], device,
            )
            selected_logits = {}

            def save(update):
                if method == "full":
                    save_file(model_tensors(model), str(method_dir / f"{update:06d}.safetensors"))
                else:
                    save_adapter(model, method_dir / f"{update:06d}", base_hash, cfg["rank"], cfg["alpha"])
                    prior_flag = model.training
                    model.eval()
                    try:
                        with torch.inference_mode():
                            selected_logits[update] = forward(model, probe)
                    finally:
                        model.train(prior_flag)

            report = fit_sft(model, fit["train"], fit["validation"], train_cfg, forward, target, save,
                             gradient_names=(lambda name: name.endswith((".A", ".B"))) if method == "lora" else None)
            best = report["best"]["update"]
            if method == "full":
                restore_weights(model, method_dir / f"{best:06d}.safetensors")
                if tensor_fingerprint(model) == frozen_fingerprint or report["trainable"] != base.config.parameter_count:
                    raise AssertionError("Full FT did not update the complete trainable model")
                report["selected_model_sha256"] = sha256(method_dir / f"{best:06d}.safetensors")
                evaluated["full"] = model.eval()
                train_reports[method] = report
                continue
            adapters = adapter_tensors(model)
            delta = {name: (after - first_adapters[name]).abs().max().item() for name, after in adapters.items()}
            reloaded, _ = load_model(args.checkpoint, base_id, device=device)
            artifact = method_dir / f"{best:06d}"
            load_adapter(reloaded, artifact, base_hash)
            merged = merge_adapters(reloaded.eval())
            save_file(model_tensors(merged), str(method_dir / "merged.safetensors"))
            restored, _ = load_model(args.checkpoint, base_id, device=device)
            restore_weights(restored, method_dir / "merged.safetensors")
            with torch.inference_mode():
                selected = forward(reloaded, probe)
                reload_err = (selected - selected_logits[best]).abs().max().item()
                merge_err = (selected - forward(merged, probe)).abs().max().item()
                disk_err = (forward(merged, probe) - forward(restored.eval(), probe)).abs().max().item()
                torch.testing.assert_close(selected, forward(merged, probe), atol=1e-5, rtol=1e-4)
            frozen = tensor_fingerprint(model) == frozen_fingerprint
            grads = report["gradient_first_attempts"]
            first_a = max(value for name, value in grads[0].items() if name.endswith(".A"))
            first_b = max(value for name, value in grads[0].items() if name.endswith(".B"))
            later_a = max(value for name, value in grads[1].items() if name.endswith(".A"))
            count = cfg["rank"] * 2 * base.config.d_model * 2 * base.config.n_layers
            if not (frozen and report["trainable"] == count and first_a == 0 and first_b > 0 and later_a > 0
                    and min(delta.values()) > 0 and reload_err == 0 and disk_err == 0):
                raise AssertionError("handwritten LoRA invariant not satisfied")
            report.update(frozen=frozen, init_error=init_error, adapter_delta_max=delta, first_a=first_a,
                          first_b=first_b, later_a=later_a, merge_max_absolute=merge_err,
                          reload_max_absolute=reload_err, merged_file_reload_max_absolute=disk_err,
                          adapter_sha256=sha256(artifact / "adapter.safetensors"),
                          merged_sha256=sha256(method_dir / "merged.safetensors"))
            evaluated["lora"] = reloaded
            train_reports[method] = report
        if train_reports["lora"]["seen_tokens"] != train_reports["full"]["seen_tokens"]:
            raise AssertionError("fine-tuning token budgets differ")
        labelled = pairs(args.tasks, args.truth, "test")
        test = build_training(tokenizer, labelled, cfg["width"])
        results = {}
        for name, model in evaluated.items():
            folder = out / name
            folder.mkdir(exist_ok=True)
            raw, batches = measure(model, test, device, 8, forward)
            csv_write(folder / "test-batches.csv", batches)
            results[name] = {"test_teacher_forced": raw, "generation": evaluate(model, tokenizer, labelled, records, cfg, folder)}
        result = {"training": train_reports, "paired_test": results, "task_manifest": task_spec}
        json_write(out / "summary.json", result)
        return result
