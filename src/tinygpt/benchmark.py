"""E04 correctness and E05/E06 paired measurements on a real checkpoint."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from statistics import median, quantiles
from time import perf_counter

import torch

from .cache import KVCache
from .checkpoint import load_model
from .config import read_json
from .correctness import error_row
from .data import identity
from .evidence import Run, csv_write, json_write, sha256
from .inference import Autoregressive

BASELINE = "manual/none"


def get_path(model, path, inputs, capacity):
    backend, policy = path.split("/")
    cache = None if policy == "none" else KVCache(model, policy, inputs.size(0), capacity)
    return Autoregressive(model, inputs, backend, cache=cache)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids.detach().cpu().tolist(), separators=(",", ":")).encode()).hexdigest()


def make_inputs(seed, batch, size, vocab, device):
    return torch.randint(4, vocab, (batch, size), generator=torch.Generator().manual_seed(seed)).to(device)


@torch.inference_mode()
def teacher_forced(model, protocol, output, model_hash):
    device = model.embedding.weight.device
    dtype = model.embedding.weight.dtype
    key = {torch.float32: "fp32_trained", torch.float16: "fp16_trained",
           torch.bfloat16: "bf16_trained"}[dtype]
    tolerance = protocol["correctness"][key]
    cfg = protocol["E04"]
    rows = []
    greedy = []
    for batch in cfg["batches"]:
        for length in cfg["prompts"]:
            for new in cfg["decode_steps"]:
                total = length + new
                tokens = make_inputs(protocol["correctness"]["seed"] + batch * 17 + length, batch, total,
                                     model.config.vocab_size, device)
                prefix = tokens[:, :length]
                baseline = get_path(model, BASELINE, prefix, total)
                expected = []
                for step in range(new + 1):
                    expected.append(baseline.logits())
                    if step < new:
                        baseline.accept(tokens[:, length + step:length + step + 1])
                for path in cfg["paths"]:
                    stepper = get_path(model, path, prefix, total)
                    for step, reference in enumerate(expected):
                        logits = stepper.logits()
                        top = reference.topk(2, dim=-1).values.float()
                        matches = logits.argmax(dim=-1) == reference.argmax(dim=-1)
                        max_error = (logits.float() - reference.float()).abs().amax(dim=-1)
                        margin = top[:, 0] - top[:, 1]
                        impossible = (~matches & (margin > 2 * max_error)).any().item()
                        row = error_row("logits", logits, reference, tolerance,
                                        path=path, batch=batch, dtype=str(dtype), device=str(device),
                                        prompt=length, decode_steps=new, step=step, model_sha256=model_hash,
                                        min_margin=margin.min().item(), max_margin=margin.max().item(),
                                        argmax_matches=int(matches.sum()), impossible_mismatch=bool(impossible))
                        if stepper.cache:
                            row["kv_length"] = stepper.cache.valid
                            if row["kv_length"] != length + step:
                                raise AssertionError("cache length deviates from absolute position")
                        rows.append(row)
                        if step < new:
                            stepper.accept(tokens[:, length + step:length + step + 1])
                if new:
                    reference = fixed_request(model, BASELINE, prefix, new)[0]
                    for path in cfg["paths"]:
                        got = fixed_request(model, path, prefix, new)[0]
                        differing = torch.where((got != reference).any(dim=0))[0].tolist()
                        greedy.append({"path": path, "prompt": length, "new": new, "batch": batch,
                                       "tokens": reference.numel(), "matches": int((got == reference).sum()),
                                       "first_difference_step": differing[0] if differing else None})
    csv_write(output / "step_logits.csv", rows)
    csv_write(output / "greedy.csv", greedy)
    result = {"checkpoint_sha256": model_hash, "dtype": str(dtype), "device": str(device),
              "rows": len(rows), "max_absolute": max(row["max_absolute"] for row in rows),
              "max_relative": max(row["max_relative"] for row in rows),
              "failed": sum(not row["within_tolerance"] or row["impossible_mismatch"] for row in rows),
              "greedy_matches": sum(row["matches"] for row in greedy), "greedy_tokens": sum(row["tokens"] for row in greedy)}
    json_write(output / "summary.json", result)
    if result["failed"]:
        raise AssertionError("E04 tolerance failure; benchmarking this configuration is disabled")
    return result


@torch.inference_mode()
def fixed_request(model, path, inputs, count, *, timed=False):
    """The same next-token argmax and output construction for all paths."""
    device = inputs.device
    cuda = timed and device.type == "cuda"
    memory = {"allocated_baseline": None, "reserved_baseline": None, "peak_allocated": None, "peak_reserved": None}
    if timed:
        sync(device)
        if cuda:
            memory["allocated_baseline"] = torch.cuda.memory_allocated(device)
            memory["reserved_baseline"] = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter() if timed else None
    session = get_path(model, path, inputs, inputs.size(1) + count)
    emitted = []
    for i in range(count):
        picked = session.logits().argmax(dim=-1, keepdim=True)
        emitted.append(picked)
        if i == 0 and timed:
            sync(device)
            first = perf_counter()
        if i + 1 < count:
            session.accept(picked)
    tokens = torch.cat(emitted, dim=-1)
    if not timed:
        return tokens, None
    sync(device)
    end = perf_counter()
    if cuda:
        memory["peak_allocated"], memory["peak_reserved"] = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    return tokens, {"ttft_s": first - start, "latency_s": end - start,
                    "tpot_s": (end - first) / (count - 1) if count > 1 else None,
                    "tokens_per_s": tokens.numel() / (end - start),
                    "decode_tokens_per_s": (tokens.numel()-inputs.size(0)) / (end-first) if count > 1 else None,
                    "forward_calls": count, "allocated_increment": (
                        memory["peak_allocated"] - memory["allocated_baseline"] if cuda else None),
                    "kv_valid_bytes": (
                        2 * model.config.n_layers * inputs.size(0) * (inputs.size(1) + count - 1)
                        * model.config.d_model * model.embedding.weight.element_size() if session.cache else 0),
                    "kv_capacity_bytes": (session.cache.bytes_at_capacity if session.cache and
                                          session.cache.policy == "static" else None), **memory}


def backend_profile(model, path, prompt, new):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        fixed_request(model, path, prompt, new)
        sync(prompt.device)
    return {event.key: event.count for event in profiler.key_averages()
            if "scaled_dot_product" in event.key or event.key in ("aten::cat", "aten::matmul", "aten::bmm")}


def summarize(rows, repeats):
    grouped = {}
    for row in rows:
        key = (row["prompt"], row["new"], row["path"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (prompt, new, path), values in grouped.items():
        valid = [row for row in values if row["status"] == "ok"]
        repeated = {row["repeat"] for row in valid}
        baseline = grouped.get((prompt, new, BASELINE), [])
        matching_baseline = [b for b in baseline if b["status"] == "ok" and b["repeat"] in repeated]
        result = {"prompt": prompt, "new": new, "path": path, "completed": len(valid), "planned": repeats}
        if valid:
            latencies = [row["latency_s"] for row in valid]
            quartiles = quantiles(latencies, n=4, method="inclusive") if len(latencies) > 1 else [latencies[0]] * 3
            result.update(latency_ms=1000*median(latencies), iqr_ms=1000*(quartiles[2]-quartiles[0]),
                          min_ms=1000*min(latencies), max_ms=1000*max(latencies),
                          ttft_ms=1000*median(row["ttft_s"] for row in valid),
                          tpot_ms=1000*median(row["tpot_s"] for row in valid) if new > 1 else None,
                          median_tokens_per_s=median(row["tokens_per_s"] for row in valid),
                          peak_allocated_bytes=max((row["peak_allocated"] or 0 for row in valid), default=0) or None,
                          peak_reserved_bytes=max((row["peak_reserved"] or 0 for row in valid), default=0) or None,
                          speedup=median(row["latency_s"] for row in matching_baseline) / median(latencies)
                          if len(matching_baseline) == len(valid) else None)
        summary.append(result)
    return sorted(summary, key=lambda row: (row["prompt"], row["new"], row["path"]))


def performance(model, protocol, out, model_hash):
    cfg = protocol["E05_E06"]
    device = model.embedding.weight.device
    rng = random.Random(cfg["seed"])
    rows = []
    start = perf_counter()
    calls = 0
    paths = cfg["paths"]
    profiles = {}
    for prompt, new in cfg["prompt_new_pairs"]:
        if prompt + new > model.config.context:
            raise ValueError("benchmark pair exceeds context")
        inputs = make_inputs(cfg["seed"] + prompt, cfg["batch"], prompt, model.config.vocab_size, device)
        prompt_digest = ids_digest(inputs)
        for repetition in range(-cfg["warmup"], cfg["repeats"]):
            order = list(paths)
            rng.shuffle(order)
            for path in order:
                calls += 1
                record = {"run_id": out.name, "model_sha256": model_hash, "seed": cfg["seed"] + prompt,
                          "prompt_sha256": prompt_digest, "repeat": repetition, "order": calls, "path": path,
                          "batch": cfg["batch"], "prompt": prompt, "new": new, "device": str(device),
                          "model_dtype": str(model.embedding.weight.dtype), "status": "ok"}
                try:
                    if perf_counter() - start > cfg["max_seconds"]:
                        raise TimeoutError("benchmark resource limit reached")
                    tokens, measurement = fixed_request(model, path, inputs, new, timed=repetition >= 0)
                    if repetition >= 0:
                        record.update(measurement)
                        record["generated_sha256"] = ids_digest(tokens)
                except (RuntimeError, TimeoutError) as error:
                    record.update(status="error", error=f"{type(error).__name__}: {error}"[:500])
                rows.append(record)
    csv_write(out / "raw.csv", rows)
    timed = [row for row in rows if row["repeat"] >= 0]
    summary = summarize(timed, cfg["repeats"])
    csv_write(out / "summary.csv", summary)
    sample = make_inputs(cfg["seed"], 1, 32, model.config.vocab_size, device)
    for path in paths:
        try:
            profiles[path] = backend_profile(model, path, sample, 4)
        except RuntimeError as error:
            profiles[path] = {"status": "UNKNOWN", "error": str(error)[:500]}
    json_write(out / "profile.json", profiles)
    result = {"measurements": len(timed), "warmup_requests": len(rows) - len(timed),
              "failures": sum(row["status"] != "ok" for row in rows), "device": str(device), "profile": profiles}
    json_write(out / "summary.json", result)
    if result["failures"]:
        raise AssertionError("E05/E06 retained failed samples; see raw.csv")
    return result


def bench_cli(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    protocol = read_json(args.protocol)
    data_id = identity(args.data)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    if args.device == "cpu" and dtype != torch.float32:
        raise ValueError("CPU E04 protocol uses FP32")
    if args.performance and dtype != torch.float32:
        raise ValueError("performance protocol was frozen for FP32")
    model, manifest = load_model(args.checkpoint, data_id, device=args.device, dtype=dtype)
    model.eval()
    digest = manifest["files"]["model.safetensors"]
    with Run(args.run, {"experiment": "E04" if not args.performance else "E04–E06",
                        "protocol_sha256": sha256(args.protocol), "checkpoint_sha256": digest,
                        "checkpoint_update": manifest["progress"]["update"], "data": asdict(data_id),
                        "precision": args.precision, "device": args.device}) as root:
        correct = root / "E04"
        correct.mkdir()
        results = {"E04": teacher_forced(model, protocol, correct, digest)}
        if args.performance:
            target = root / "E05-E06"
            target.mkdir()
            results["E05-E06"] = performance(model, protocol, target, digest)
        return results
