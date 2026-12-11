"""Real-corpus training and held-out evaluation over fixed document windows."""
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import torch

from .checkpoint import load_model, restore_training, save_checkpoint
from .config import ModelConfig, read_json
from .data import TokenWindows, identity
from .evidence import Run, csv_write, json_write
from .model import TinyGPT
from .training import BatchSequence, TrainConfig, lr_for, measure, seed_all, update_group


def forward_with(model, ids, *, backend):
    return model(ids, backend=backend)


def windows_record(dataset):
    return {"windows": len(dataset), "width": dataset.width, "effective_targets": len(dataset)*dataset.width,
            "dropped_targets": dataset.dropped_targets, "pre_window_targets": dataset.total_targets}


def execute_training(model, cfg, train_set, valid_set, training_out, artifacts, provenance,
                     *, resume=None, stop_after=None):
    if cfg.width > model.config.context:
        raise ValueError("training width exceeds model context")
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.1)
    scaler = torch.amp.GradScaler(cfg.device, enabled=cfg.precision == "fp16")
    sequence = BatchSequence(train_set, cfg.microbatch, cfg.accumulate, cfg.seed)
    forward = partial(forward_with, backend=cfg.backend)
    if resume:
        progress = restore_training(resume, model, provenance, cfg, optimizer, scaler)
        update, attempt, seen = (progress[name] for name in ("update", "attempt", "seen_tokens"))
    else:
        update = attempt = seen = 0
    stop = cfg.updates if stop_after is None else stop_after
    if not update < stop <= cfg.updates:
        raise ValueError("stop update must advance the checkpoint and respect the frozen budget")
    start = perf_counter()
    if cfg.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    measurements = []
    best_metric = float("inf")
    best = None
    baseline, valid_rows = measure(model, valid_set, cfg.device, cfg.eval_batch, forward)
    measurements.append(dict(baseline, update=update, phase="initial" if resume is None else "resume"))
    csv_write(training_out / f"validation-{update:06d}.csv", valid_rows)
    first_name, first_param = next(model.named_parameters())
    first_weight = first_param.detach().clone()

    model.train()
    skipped = 0
    with (training_out / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        while update < stop:
            if perf_counter() - start > cfg.seconds:
                raise TimeoutError("training exceeded the predeclared wall-clock budget")
            for group in optimizer.param_groups:
                group["lr"] = lr_for(update, cfg)
            step = update_group(model, params, optimizer, scaler, sequence.group(attempt), cfg, forward)
            attempt += 1
            seen += step["effective_tokens"]
            if step["updated"]:
                update += 1
            else:
                skipped += 1
            step.update(update=update, attempt=attempt, learning_rate=optimizer.param_groups[0]["lr"],
                        seen_tokens=seen)
            log.write(json.dumps(step, allow_nan=False) + "\n")
            if step["updated"] and (update % cfg.check_every == 0 or update == stop):
                summary, valid_rows = measure(model, valid_set, cfg.device, cfg.eval_batch, forward)
                summary.update(update=update, phase="validation")
                measurements.append(summary)
                csv_write(training_out / f"validation-{update:06d}.csv", valid_rows)
                checkpoint = artifacts / f"update-{update:06d}"
                save_checkpoint(checkpoint, model, provenance, cfg, optimizer, scaler,
                                {"update": update, "attempt": attempt, "seen_tokens": seen,
                                 "next_indices": sequence.indices(attempt)})
                if summary["loss"] < best_metric:
                    best_metric, best = summary["loss"], checkpoint
                json_write(training_out / "heartbeat.json", {"last_update": update, "seen_tokens": seen,
                                                              "selected_checkpoint": best.as_posix(),
                                                              "validation": summary})
                print(f"update={update} seen={seen} val_nll={summary['loss']:.6f} val_ppl={summary['ppl']:.3f}",
                      flush=True)
    csv_write(training_out / "validation.csv", measurements)
    data = {"updates": update, "attempts": attempt, "amp_skipped": skipped, "seen_tokens": seen,
            "seconds": perf_counter() - start, "first_weight_name": first_name,
            "weight_delta_max": (first_weight - first_param).detach().abs().max().item(),
            "train": windows_record(train_set) if hasattr(train_set, "width") else None,
            "validation": windows_record(valid_set) if hasattr(valid_set, "width") else None,
            "parameters": sum(p.numel() for p in params), "selected_checkpoint": best.as_posix(),
            "selected_validation_loss": best_metric,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cfg.device == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cfg.device == "cuda" else None}
    json_write(training_out / "summary.json", data)
    return data


def train_cli(args):
    planned = read_json(args.training)
    config = TrainConfig(**planned)
    data_id = identity(args.data)
    model_cfg = ModelConfig(**read_json(args.model))
    if data_id.vocab_size != model_cfg.vocab_size:
        raise ValueError("model vocabulary and prepared tokenizer do not match")
    artifacts = args.artifacts
    with Run(args.run, {"experiment": "E03", **asdict(config), "model": asdict(model_cfg),
                        "data": asdict(data_id), "resume": args.resume.as_posix() if args.resume else None,
                        "requested_stop": args.stop_after}) as path:
        torch.set_num_threads(4)
        seed_all(config.seed)
        model = TinyGPT(model_cfg).to(config.device)
        train = TokenWindows.load(args.data, "train", config.width)
        valid = TokenWindows.load(args.data, "validation", config.width)
        return execute_training(model, config, train, valid, path, artifacts, data_id,
                                resume=args.resume, stop_after=args.stop_after)


def evaluate_cli(args):
    data_id = identity(args.data)
    model, manifest = load_model(args.checkpoint, data_id, device=args.device)
    config = TrainConfig(**manifest["training"])
    with Run(args.run, {"experiment": "E03-heldout", "device": args.device, "split": args.split,
                        "checkpoint_sha256": manifest["files"]["model.safetensors"],
                        "data": asdict(data_id), "width": config.width, "precision": "float32"}) as out:
        torch.set_num_threads(4)
        data = TokenWindows.load(args.data, args.split, config.width)
        summary, rows = measure(model, data, args.device, config.eval_batch,
                                partial(forward_with, backend=config.backend))
        csv_write(out / "batches.csv", rows)
        result = {**summary, "windows": windows_record(data), "checkpoint_update": manifest["progress"]["update"]}
        json_write(out / "summary.json", result)
        return result
