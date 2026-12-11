"""Token-weighted optimization, deterministic sample order and evaluation."""
from contextlib import nullcontext
from dataclasses import dataclass
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .config import positive, real

IGNORE = -100


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    updates: int
    seconds: int
    width: int
    microbatch: int
    accumulate: int
    learning_rate: float
    warmup: int
    check_every: int
    precision: str
    device: str
    backend: str = "sdpa"
    clip: float = 1.0
    eval_batch: int = 8

    def __post_init__(self):
        for field in ("updates", "seconds", "width", "microbatch", "accumulate", "check_every", "eval_batch"):
            positive(field, getattr(self, field))
        positive("seed", self.seed, minimum=0)
        positive("warmup", self.warmup, minimum=0)
        real("learning_rate", self.learning_rate, 0, 1, open_low=True)
        real("clip", self.clip, 0, 1000, open_low=True)
        if self.device not in ("cpu", "cuda") or self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("invalid device or precision")
        if self.device == "cpu" and self.precision != "fp32":
            raise ValueError("this training protocol uses CPU FP32 only")
        if self.backend not in ("manual", "sdpa") or self.warmup >= self.updates:
            raise ValueError("invalid attention backend or warmup length")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def nll_sum(logits, labels):
    if logits.shape[:-1] != labels.shape or labels.dtype != torch.long:
        raise ValueError("cross entropy requires aligned int64 labels")
    # Upcast explicitly: some autocast dispatches return FP32 after low-precision rounding.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           reduction="sum", ignore_index=IGNORE)


def perplexity(nll):
    if not math.isfinite(nll):
        raise ValueError("nonfinite NLL")
    return math.exp(nll) if nll < math.log(float.fromhex("0x1.fffffffffffffp+1023")) else None


def reduced(rows):
    nll = math.fsum(row["nll_sum"] for row in rows)
    tokens = sum(row["effective_tokens"] for row in rows)
    if tokens <= 0:
        raise ValueError("no supervised targets")
    loss = nll / tokens
    return {"nll_sum": nll, "effective_tokens": tokens, "loss": loss, "ppl": perplexity(loss)}


def batch(dataset, indices):
    inputs, labels = zip(*(dataset[index] for index in indices))
    return torch.stack(inputs), torch.stack(labels)


class BatchSequence:
    """Any optimizer group can be reconstructed from its absolute attempt index."""
    def __init__(self, dataset, microbatch, accumulate, seed):
        if len(dataset) == 0:
            raise ValueError("no full windows in the selected dataset")
        self.dataset = dataset
        self.microbatch = microbatch
        self.group_size = microbatch * accumulate
        self.seed = seed
        self.per_epoch = math.ceil(len(dataset) / self.group_size)
        self.epoch = -1
        self.order = []

    def indices(self, attempt):
        epoch, group = divmod(attempt, self.per_epoch)
        if self.epoch != epoch:
            self.order = torch.randperm(len(self.dataset), generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            self.epoch = epoch
        return self.order[group*self.group_size:(group+1)*self.group_size]

    def group(self, attempt):
        indices = self.indices(attempt)
        return [batch(self.dataset, indices[i:i + self.microbatch]) for i in range(0, len(indices), self.microbatch)]


def lr_for(update, config):
    if update < config.warmup:
        return config.learning_rate * (update + 1) / config.warmup
    decay_fraction = (update - config.warmup) / max(1, config.updates - config.warmup - 1)
    return config.learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * decay_fraction)) / 2)


def autocast_for(config):
    if config.precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    return torch.autocast(config.device, dtype)


def update_group(model, params, optimizer, scaler, group, config, forward, *, capture_gradient=False):
    tokens = sum(int((targets != IGNORE).sum()) for _, targets in group)
    if tokens < 1:
        raise ValueError("cannot update with all targets ignored")
    started = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    summed = torch.zeros((), device=config.device, dtype=torch.float64)
    for ids, targets in group:
        inputs = ids.to(config.device)
        labels = targets.to(config.device)
        with autocast_for(config):
            logits = forward(model, inputs)
            loss = nll_sum(logits, labels)
        summed += loss.detach()
        scaler.scale(loss / tokens).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(params, config.clip, error_if_nonfinite=not scaler.is_enabled())
    gradient = {}
    if capture_gradient:
        gradient = {name: param.grad.norm().item() for name, param in model.named_parameters() if param.grad is not None}
    original_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    actual = scaler.get_scale() >= original_scale
    nll = summed.item()
    if not math.isfinite(nll):
        raise FloatingPointError("training NLL was nonfinite")
    result = {"nll_sum": nll, "effective_tokens": tokens, "loss": nll / tokens,
              "gradient_norm": norm.item() if norm.isfinite().item() else None, "updated": actual}
    result["elapsed_seconds"] = perf_counter() - started
    result["tokens_per_second"] = tokens / result["elapsed_seconds"]
    if capture_gradient:
        result["parameter_gradient_norms"] = gradient
    return result


@torch.inference_mode()
def measure(model, dataset, device, batch_size, forward, *, correctness=False):
    was_training = model.training
    model.eval()
    rows = []
    try:
        for i in range(0, len(dataset), batch_size):
            inputs, targets = batch(dataset, range(i, min(i + batch_size, len(dataset))))
            inputs, targets = inputs.to(device), targets.to(device)
            logits = forward(model, inputs)
            row = {"nll_sum": nll_sum(logits, targets).item(), "effective_tokens": int((targets != IGNORE).sum())}
            if correctness:
                row["correct"] = int(((logits.argmax(dim=-1) == targets) & (targets != IGNORE)).sum())
            rows.append(row)
        summary = reduced(rows)
        if correctness:
            summary["token_accuracy"] = sum(row["correct"] for row in rows) / summary["effective_tokens"]
        return summary, rows
    finally:
        model.train(was_training)
