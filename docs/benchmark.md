# Benchmark methodology

The preserved CUDA experiment uses one trained checkpoint and identical request seeds, token IDs, B/P/N, FP32 precision, and fixed N. Five paths are paired in each replicate. Preallocation occurs within request timing. CUDA synchronization brackets the measured request. Aggregate data cover 140 timed requests, 60 warmups, and 28 timed pair cells.

TTFT is elapsed model-only request time until the first token is available. TPOT uses the elapsed interval after the first token divided by N−1. Total throughput is B×N divided by request wall time. Dynamic cache can temporarily allocate old, new, and combined arrays. Reported CUDA allocated and reserved memory have distinct allocator meanings.

| RTX 5060 Laptop, FP32, B=1, P=256, N=64 | Median ms | Repeats |
|---|---:|---:|
| Manual/reference prefix recompute | 218.51 | 7 |
| Manual/dynamic | 197.20 | 7 |
| Manual/preallocated | 154.35 | 7 |
| SDPA/reference prefix recompute | 161.36 | 7 |
| SDPA/preallocated | 173.05 | 7 |

Manual preallocation takes roughly 29.36% less time in this group. The SDPA static route takes longer than SDPA without cache in the same group. The ATen dispatcher observed efficient attention; the CUDA activity trace was unavailable. State the checkpoint, hardware, dtype and paired input shape for each comparison.

[Raw timing rows](../results/benchmark/raw.csv) · [Median, IQR and memory summary](../results/benchmark/summary.csv) · [Per-step logits](../results/cache/step-logits.csv)
