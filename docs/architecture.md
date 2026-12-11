# Architecture

~~~mermaid
flowchart LR
    M["Pinned text corpus"] --> T["Byte-Level BPE and split manifests"]
    T --> W["Document windows and next-token labels"]
    W --> D["Pre-LN Decoder with RoPE and tied weights"]
    D --> C["Validation-selected checkpoint"]
    C --> I["Manual / SDPA and request-local KV state"]
    C --> L["Full FT and handwritten LoRA"]
    Q["Pinned Qwen weights and tokenizer"] --> P["Assistant-only PEFT/SFT"]
    I --> E["Token iterator and SSE"]
    P --> J["Synchronous JSON generation"]
    L --> R["Paired structured scores"]
    J --> R
~~~

| Contract | Code |
|---|---|
| Tokenizer and split identity | [Data preparation](../src/tinygpt/data.py), compiled prepared-data manifest, and tokenizer SHA256 |
| Decoder shape | [Model](../src/tinygpt/model.py), [B,T] → [B,T,d] → [B,T,V], shared embedding/head parameter |
| Absolute positions | [Attention](../src/tinygpt/attention.py), j ≤ p+i on new queries and full K/V prefix |
| Training and selection | [Train loop](../src/tinygpt/train_core.py), effective-token NLL, minimum validation NLL |
| Recovery | [Checkpoint reader](../src/tinygpt/checkpoint.py), safetensors and explicitly trusted local trainer state |
| Local generation | [Token iterator](../src/tinygpt/inference.py), request-local state and RNG, TinyGPT SSE and Qwen JSON |

The cache stores post-RoPE K and original V in layer order. Dynamic append allocates a new tensor along the sequence dimension. Static append validates capacity before writes and exposes only the valid prefix. An interrupted layer write invalidates that request's state.
