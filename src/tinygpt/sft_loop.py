"""Shared supervised training bookkeeping for manual LoRA and HF experiments."""
from time import perf_counter

import torch

from .evidence import csv_write, json_write
from .training import BatchSequence, lr_for, measure, update_group


def fit_sft(model, training, validation, cfg, forward, out, save_selected, *, gradient_names=None):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("SFT has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    group = BatchSequence(training, cfg.microbatch, cfg.accumulate, cfg.seed)
    scaler = torch.amp.GradScaler(cfg.device, enabled=cfg.precision == "fp16")
    trace, evals, grad = [], [], []
    best = None
    seen, attempt, update = 0, 0, 0
    model.train()
    if cfg.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    initial = measure(model, validation, cfg.device, cfg.eval_batch, forward)[0]
    evals.append(dict(initial, update=0))
    while update < cfg.updates:
        if perf_counter() - start > cfg.seconds:
            raise TimeoutError("SFT reached its time budget")
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = lr_for(update, cfg)
        row = update_group(model, params, optimizer, scaler, group.group(attempt), cfg, forward,
                           capture_gradient=bool(gradient_names) and attempt < 3)
        attempt += 1
        seen += row["effective_tokens"]
        if row["updated"]:
            update += 1
        gradients = row.pop("parameter_gradient_norms", None)
        if gradients is not None:
            grad.append({name: value for name, value in gradients.items() if gradient_names(name)})
        trace.append(dict(row, update=update, attempt=attempt, seen_tokens=seen,
                          learning_rate=optimizer.param_groups[0]["lr"]))
        if row["updated"] and (update % cfg.check_every == 0 or update == cfg.updates):
            validation_metrics, raw = measure(model, validation, cfg.device, cfg.eval_batch, forward)
            evals.append(dict(validation_metrics, update=update))
            csv_write(out / f"validation-{update:06d}.csv", raw)
            if best is None or validation_metrics["loss"] < best["loss"]:
                save_selected(update)
                best = dict(validation_metrics, update=update)
    csv_write(out / "training.csv", trace)
    csv_write(out / "validation.csv", evals)
    result = {"seen_tokens": seen, "updates": update, "attempts": attempt, "best": best,
              "initial": initial, "trainable": sum(p.numel() for p in params), "total": sum(p.numel() for p in model.parameters()),
              "seconds": perf_counter()-start, "gradient_first_attempts": grad,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cfg.device == "cuda" else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cfg.device == "cuda" else None}
    json_write(out / "training_summary.json", result)
    return result
