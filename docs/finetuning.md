# Fine-tuning and extraction results

Handwritten LoRA keeps the base frozen and trains A/B at the Q and V projections. With r=8 the actual total is 32,768 trainable parameters. Full FT and LoRA each performed 180 updates over 90,335 supervised tokens. Strict task success was 0/96 for base, Full FT and LoRA. The Full FT condition reached 96/96 valid JSON and 43/480 correct fields. A low teacher-forced loss can coexist with incorrect IDs when decoding from the model's own prefix.

The Qwen experiment starts from the actual Qwen2.5-0.5B-Instruct snapshot at revision `7ae557604adf67be50417f59c2c2f167def9a775`, uses the native chat template, and supervises only assistant text and EOS. The 120-step run used 38,943 supervised targets and selected update 30 by validation loss. It trained 540,672 parameters.

| Same 72 Chinese synthetic tasks | Strict successes |
|---|---:|
| Base zero-shot | 0 |
| Base with two demonstrations | 23 |
| SFT zero-shot | 55 |

The historical BF16 merge exceeded its frozen tolerance. The separately evaluated FP32 merge passed; the live route uses the unmerged adapter. The two experiments use different language data, tokenizers, budgets and bases. Historic raw outputs and gold are kept separately; this directory contains aggregate evidence plus a runnable generator for independent synthetic experiments. A known seed can recreate the corresponding synthetic task, so those tasks do not represent a confidential assessment. [Aggregate records](../results/tasks/summary.json) · [Pinned model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
