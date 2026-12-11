# Reproduction guide

Run commands from the candidate repository root. Use unique output directories for separate runs. For Windows execute with the venv interpreter or activate the appropriate environment. On Bash activate with `source .venv/bin/activate`. The offline probes require the corresponding dependencies to have been installed once. The original fixture is included; formal corpus and external pretrained weights are obtained separately.

Install the pinned setuptools before an editable install with `--no-build-isolation`. This is the same setup used for the local Windows replay. A missing checkpoint is reported with its exact path. For generation, select the new run's checkpoint from `summary.json` and supply the data prepared for that run.

## A. CPU Quick Start

Use the CPU installation commands in the [README](../README.md#start-on-cpu) with the `data,test,serving` extras.

~~~shell
python tools/quickstart.py --output runs/quickstart
python -m pytest -q
python tools/audit_public.py
~~~

The command prepares new Byte-Level data, executes 12 optimizer updates, reloads the validation-selected checkpoint from its own run, then evaluates, generates, and checks cache equivalence. The small held-out result is an exercise result. Start the same weights and tokenizer as a local service after the quick start.

~~~bash
ckpt="$(python -c 'import json; print(json.load(open("runs/quickstart/summary.json"))["selected_checkpoint"])')"
python -m tinygpt.cli serve --checkpoint "$ckpt" --data runs/quickstart/prepared --device cpu --port 8765
~~~

Open the page once the service is ready. Use the PowerShell block in the README on Windows. [Local CPU page](http://127.0.0.1:8765/) · [Serving contract](serving.md)

## B. Core reproduction with WikiText-2

For CUDA on the measured Windows hardware, first install `torch==2.9.0+cu128` from `https://download.pytorch.org/whl/cu128`. Install `.[data,test,serving]` and run `python -m pip check`. The CPU wheel is sufficient for data preparation, numerical tests, local generation and real CPU serving. The formal training config requests CUDA/BF16.

The official raw archive is about 7.75 MB total. The downloader verifies each member before publishing it. Reuse an explicitly supplied copy with `python tools/get_corpus.py --reuse /path/to/wikitext2`; the same size and SHA checks run.

~~~powershell
python tools/get_corpus.py
python -m tinygpt.cli prepare-data
python -m tinygpt.cli inspect-env --cuda
python -m tinygpt.cli train --training configs/train_main.json --run runs/core --artifacts artifacts/core
$ckpt = (Get-Content runs/core/summary.json -Raw | ConvertFrom-Json).selected_checkpoint
python -m tinygpt.cli evaluate --checkpoint $ckpt --split test --device cuda --run runs/core-test
python -m tinygpt.cli generate --checkpoint $ckpt --device cpu --prompt "The city was founded in" --new 16 --backend sdpa --cache static
python -m tinygpt.cli benchmark --checkpoint $ckpt --device cuda --run runs/core-cache
python -m tinygpt.cli lora --checkpoint $ckpt --config configs/lora_r2.json --run runs/core-lora --artifacts artifacts/core-lora
~~~

To verify the pipeline with a short new run, add `--stop-after 2` to the train step and use `configs/lora_probe.json` for the LoRA step. The short weights are only an integration check. Use `--performance` for a deliberate benchmark run after numerical agreement, with an unused output directory. The recorded formal training took about 36.12 seconds on the reference GPU including evaluation and saves; acquisition, preprocessing and runtime initialization are separate. [Details](benchmark.md)

The same checkpoint selection on Bash:

~~~bash
ckpt="$(python -c 'import json; print(json.load(open("runs/core/summary.json"))["selected_checkpoint"])')"
python -m tinygpt.cli evaluate --checkpoint "$ckpt" --split test --device cuda --run runs/core-test
python -m tinygpt.cli generate --checkpoint "$ckpt" --prompt 'The city was founded in' --new 16 --backend sdpa --cache static
~~~

## C. Real Qwen adapter training and serving

Install `.[hf,serving]` in the appropriate CUDA environment. Base weights use about 988 MB on disk plus the tokenizer and metadata. All model loads use the pinned snapshot locally. A complete existing copy is eligible for `--reuse`, even on a machine without an HF cache.

~~~powershell
python tools/get_hf_weights.py
python -m tinygpt.cli hf-sft --config configs/qwen_probe.json --run runs/hf-probe --artifacts artifacts/hf-probe
$update = (Get-Content runs/hf-probe/formal/training_summary.json -Raw | ConvertFrom-Json).best.update
$adapter = 'artifacts/hf-probe/update-{0:D6}' -f [int]$update
$ckpt = (Get-Content runs/core/summary.json -Raw | ConvertFrom-Json).selected_checkpoint
python experiments/http_live.py --device cuda --checkpoint $ckpt --hf --hf-adapter $adapter --run runs/http-hf
~~~

The probe executes actual PEFT updates on a new small synthetic split and evaluates the saved candidate. Its small mode proves training, scoring, and deployment integration. It has a different seed and task budget from the historical 72-case experiment. `configs/hf_sft.json` records the full historical run parameters. The full BF16 configuration can fail the optional merge tolerance after writing training and evaluation outputs. Load the validation-selected **unmerged** checkpoint for serving. The adapter path can be computed in Bash with `printf 'artifacts/hf-probe/update-%06d' "$update"` after reading `best.update` from the same summary.

~~~powershell
python -m tinygpt.cli serve --checkpoint $ckpt --device cuda --hf-spec configs/hf_qwen_identity.json --hf-snapshot artifacts/hf/qwen --hf-adapter $adapter --port 8765
~~~

The browser UI is available at [localhost](http://127.0.0.1:8765/). The synchronous Qwen route requires regeneration or independent provision of an appropriate adapter. [Serving contract](serving.md) · [Expected results and precision](finetuning.md)
