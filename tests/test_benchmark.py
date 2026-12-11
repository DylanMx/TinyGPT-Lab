import math

import torch

from tinygpt.benchmark import fixed_request, summarize
from tinygpt.config import ModelConfig
from tinygpt.model import TinyGPT


def test_benchmark_counts_and_measured_metric_arithmetic():
    model = TinyGPT(ModelConfig(23, 16, 2, 1, 16)).eval()
    inputs = torch.tensor([[1, 5, 7, 11]])
    expected, base = fixed_request(model, "manual/none", inputs, 4, timed=True)
    actual, stat = fixed_request(model, "sdpa/static", inputs, 4, timed=True)
    assert torch.equal(expected, actual)
    assert stat["forward_calls"] == 4
    assert 0 < stat["ttft_s"] < stat["latency_s"]
    assert math.isclose(stat["tpot_s"], (stat["latency_s"] - stat["ttft_s"])/3)
    assert math.isclose(stat["tokens_per_s"], 4 / stat["latency_s"])
    assert stat["kv_valid_bytes"] == 2*1*7*16*4
    assert stat["kv_capacity_bytes"] == 2*1*8*16*4
    assert base["peak_allocated"] is None
    _, single = fixed_request(model, "manual/none", inputs, 1, timed=True)
    assert single["tpot_s"] is None and single["decode_tokens_per_s"] is None


def test_summary_partially_failed_paths_only_compare_paired_repetitions():
    records = []
    for repeat in range(3):
        for path in ("manual/none", "manual/static"):
            good = not (path == "manual/static" and repeat == 1)
            latency = ([1., 6., 3.] if path == "manual/none" else [1., 2., 1.])[repeat]
            records.append(dict(path=path, prompt=32, new=16, repeat=repeat, status="ok" if good else "error",
                                latency_s=latency, ttft_s=.5, tpot_s=.25, tokens_per_s=16/latency,
                                peak_allocated=None, peak_reserved=None))
    output = summarize(records, 3)
    assert output[1]["speedup"] == 2 and output[1]["completed"] == 2
