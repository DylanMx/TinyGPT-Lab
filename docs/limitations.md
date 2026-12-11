# Limitations

- TinyGPT is a small English language model that has repetitive and malformed generations. E07 demonstrates valid training and merging with low structured generation success.
- Timing applies to measured cases and hardware. Default CUDA continuation is not bitwise identical; a separately deterministic experiment verified controlled restart.
- Historical aggregate task labels and outputs are not bundled. Public checks reconstruct saved statistical summaries. New runs use generated synthetic tasks and new artifacts.
- The local API has a bounded single-process scope. Large batch padding, distributed inference, shared cross-request caches, continuous batching, and hard real-time cancellation are outside that scope.
- Qwen BF16 merge exceeded the frozen tolerance. Deployment uses unmerged PEFT weights. The Qwen HTTP route returns synchronous JSON.
