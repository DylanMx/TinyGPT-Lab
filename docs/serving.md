# Local HTTP inference

Serving binds to `127.0.0.1`. TinyGPT loads a verified checkpoint and corresponding tokenizer. Models, sampling and cache routes are chosen from known capabilities. The browser can submit a prompt and plot the saved benchmark.

| Method | Route | Contract |
|---|---|---|
| GET | `/health` and `/models` | Readiness and loaded model identities |
| POST | `/tokenize` | Actual encoding performed by the selected backend |
| POST | `/generate` | JSON completion, generated token IDs, stop and latency |
| POST | `/generate/stream` | TinyGPT token iterator, SSE meta, delta snapshots, and one terminal event |

Requests validate byte size, content, budget and model capability. Admission is bounded; a full queue returns 429. Absolute deadline includes waiting. A client disconnect signals cooperative cancellation, and active resources remain accounted for until the worker finishes. Qwen supports synchronous generation through its own cache. Its separate first-token metrics are unavailable.

To exercise a real independent worker, run `python experiments/http_live.py --device cpu --checkpoint <selected-checkpoint> --run runs/http-cpu` after installing serving dependencies. CUDA with `--hf --hf-adapter <selected-adapter>` also checks a real Qwen response. Use the data and model paths selected in the [guide](reproduce.md).
