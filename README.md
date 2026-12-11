# TinyGPT Lab — From-Scratch Transformer, KV Cache & LoRA

A 4,198,912-parameter decoder-only Transformer implemented in PyTorch. The project covers manual multi-head attention, RoPE, tied weights, autoregressive training on WikiText-2, and five inference paths across Manual Attention, SDPA, and three KV-cache modes.

轻量级语言模型训练、推理和评测工程。包含真实 WikiText-2 训练、手写 LoRA、真实 Qwen PEFT/SFT，以及有界队列和逐 token SSE 的本机服务。

## Local inference demo

![Local TinyGPT page showing the prompt, 32-token continuation, cache settings, and latency metrics.](docs/figures/local-streaming.png)

This screenshot captures one CPU FP32 request to the formal TinyGPT Main checkpoint using SDPA and a preallocated KV cache. The browser observed incremental output before the terminal event. The displayed timing and throughput belong to this request. The optional CUDA service loads the Qwen SFT adapter alongside TinyGPT and returns Qwen output as one JSON response. [Local API and SSE](docs/serving.md) · [CUDA and Qwen setup](docs/reproduce.md#c-real-qwen-adapter-training-and-serving)

## Start on CPU

Python 3.13 and an official CPU wheel. Commands run at the repository root. After dependency installation, this path uses local original fixture text and trains its own checkpoint.

~~~powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install 'torch==2.9.0+cpu' --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install 'setuptools==80.9.0' --index-url https://pypi.org/simple
& $py -m pip install --no-build-isolation -e '.[data,test,serving]'
& $py -m pip check
& $py -m pytest -q
& $py tools/quickstart.py --output runs/quickstart
& $py tools/audit_public.py
$ckpt = (Get-Content runs/quickstart/summary.json -Raw | ConvertFrom-Json).selected_checkpoint
& $py -m tinygpt.cli serve --checkpoint $ckpt --data runs/quickstart/prepared --device cpu --port 8765
~~~

Open the local page after the server starts. The CPU exercise reports `DEMO_ONLY` and trains, reloads, and serves weights from its own bundled text fixture. The screenshot above used the formal WikiText-2 checkpoint. On Unix, activate the venv and use the commands in the reproduction guide. Checkpoints, pretrained weights, and adapters are generated or obtained separately. [Local CPU page](http://127.0.0.1:8765/) · [Formal training and reproducibility](docs/reproduce.md)

## Preserved measurements

| Experiment | Result |
|---|---|
| Language modeling | WikiText-2 raw, 4,198,912 parameters, 2,000 CUDA updates and 4,095,744 cumulative targets. Test PPL **90.17984** over 360,192 fixed-window targets. |
| Numerical agreement | Identical checkpoint and token sequences, CUDA FP32, max logits difference **3.338e-6** across 320 comparison rows. Greedy **300/300**. |
| Paired inference | RTX 5060 Laptop, CUDA FP32, B=1, 256 prompt tokens + 64 generated tokens, 7 measured requests per route. Manual no cache **218.51 ms**, dynamic **197.20 ms**, preallocated **154.35 ms**, a **1.416×** speedup for preallocated Manual vs. no-cache Manual. SDPA no cache **161.36 ms**, preallocated **173.05 ms**. |
| Handwritten LoRA | 32,768 trainable parameters. Full FT produced 96/96 valid JSON, 43/480 correct fields, and 0/96 exact records. All three TinyGPT conditions have 0/96 strict success. |
| PEFT/SFT | Real Qwen2.5-0.5B-Instruct, same 72 Chinese synthetic work orders. Zero-shot **0/72**, two-shot **23/72**, SFT **55/72**. Deployment uses the unmerged adapter. |

![Five inference routes measured on one trained checkpoint](docs/figures/e05_e06_cuda.png)

The table and chart report historical measurements. Preallocation slowed SDPA in the 256+64 group. The E07 model learned aspects of JSON format while exact extraction remained at 0/96. Qwen's BF16 merge exceeded the frozen numerical tolerance, so serving uses the unmerged adapter. `python tools/audit_public.py` reconstructs the bundled statistics from CSV and JSON. [Run and checkpoint identities](results/provenance.json) · [Benchmark protocol](docs/benchmark.md) · [Fine-tuning results](docs/finetuning.md)

## Implementation

- [Architecture and ownership](docs/architecture.md) · [Model](src/tinygpt/model.py) · [Attention](src/tinygpt/attention.py) · [KV cache](src/tinygpt/cache.py)
- [Training and checkpointing](src/tinygpt/train_core.py) · [Handwritten LoRA](src/tinygpt/lora.py) · [Local HTTP and SSE](docs/serving.md)
- [Verified reproduction scope](docs/verified-reproduction.md) · [Limits and negative results](docs/limitations.md) · [MIT License](LICENSE) · [Third-party sources](NOTICE.md)
