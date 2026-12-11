from decimal import localcontext
import json
from pathlib import Path

import pytest

from tinygpt import cli
from tinygpt.tasks import score_outputs, score_text


def gold(case_id="R12345"):
    return {"id": case_id, "optimizer": "sgd", "lr": 0.0001, "steps": 2, "rel_l2": None}


def with_lr(number, case_id="R12345"):
    return json.dumps(gold(case_id)).replace("0.0001", number)


def test_extreme_number_does_not_interrupt_frozen_pairing():
    items = [({"case_id": name, "family": 8}, gold(name)) for name in ("R12345", "R12346")]
    responses = [{"case_id": "R12345", "text": with_lr("1e999999999")},
                 {"case_id": "R12346", "text": with_lr("1e-4", "R12346")}]
    metrics, rows = score_outputs(responses, items)
    assert (metrics["total"], metrics["strict_success"], metrics["total_fields"]) == (2, 1, 10)
    assert rows[0]["json_valid"] and not rows[0]["schema_valid"]
    assert rows[0]["error_code"] == "NUMBER_OUT_OF_BOUNDS" and not rows[0]["lr_ok"]
    assert rows[1]["strict_success"] and rows[1]["error_code"] is None


@pytest.mark.parametrize("number", ["1e-999999999", "1e9999999999999999999999999999", "5"*4500],
                         ids=["tiny-exponent", "unrepresentable-exponent", "long-integer"])
def test_outside_numeric_resource_bounds_still_counts_as_json(number):
    scored = score_text(with_lr(number), gold())
    assert scored["json_valid"] and not scored["schema_valid"] and not scored["strict_success"]
    assert scored["error_code"] == "NUMBER_OUT_OF_BOUNDS"


def test_decimal_tolerance_is_exact_and_independent_of_caller_context():
    with localcontext() as ctx:
        ctx.prec = 2
        assert score_text(with_lr("0.000100001"), gold())["strict_success"]
        assert not score_text(with_lr("0.000100001000000000000000000001"), gold())["strict_success"]
        assert score_text(with_lr("1e-4"), gold())["missing_ok"]


def test_prediction_depth_and_size_limits():
    assert score_text("["*33+"0"+"]"*33, gold())["error_code"] == "NESTING_LIMIT"
    assert score_text(" "*16385+"{}", gold())["error_code"] == "TEXT_LIMIT"
    assert score_text(with_lr("[0.0001]"), gold())["json_valid"]
    assert not score_text(with_lr("-0.0001"), gold())["schema_valid"]


def test_corrupt_gold_is_never_scored_as_model_failure():
    with pytest.raises(ValueError, match="gold"):
        score_text("invalid prediction", gold() | {"lr": "1e999999999"})
    with pytest.raises(ValueError, match="gold"):
        score_text("invalid prediction", gold() | {"steps": True})
    with pytest.raises(ValueError, match="gold"):
        score_outputs([{"case_id":"R12345","text":with_lr("1e-4")}],
                      [({"case_id":"R12345","family":8}, gold("R12346"))])


def test_frozen_pairing_rejects_duplicate_and_extra_ids():
    items = [({"case_id": name, "family": 8}, gold(name)) for name in ("R12345", "R12346")]
    okay = {"case_id": "R12345", "text": with_lr("1e-4")}
    for responses in ([okay,okay],[okay],[okay,okay|{"case_id":"R99999"}]):
        with pytest.raises(ValueError, match="frozen test IDs"):
            score_outputs(responses, items)


def test_lora_default_selects_validated_config(monkeypatch, tmp_path):
    observed = []
    monkeypatch.setattr(cli, "lora", observed.append)
    rc = cli.main(["lora", "--checkpoint", str(tmp_path/"actual"),
                   "--run", str(tmp_path/"run"), "--artifacts", str(tmp_path/"artifacts")])
    assert rc == 0
    assert observed[0].config == Path("configs/lora_r2.json")
    config = json.loads(observed[0].config.read_text(encoding="utf-8"))
    assert (config["width"], config["gen_max"]) == (224,64)
