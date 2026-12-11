"""Sampling and genuine step-wise generation over a local model."""
from dataclasses import dataclass

import torch

from .config import positive, real
from .data import BOS, EOS, encode


@dataclass(frozen=True)
class Sampling:
    mode: str = "greedy"
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    seed: int = 117

    def __post_init__(self):
        if self.mode not in ("greedy", "sample"):
            raise ValueError("sampling mode must be greedy or sample")
        real("temperature", self.temperature, 0, 1000, open_low=True)
        real("top_p", self.top_p, 0, 1, open_low=True)
        positive("seed", self.seed, minimum=0)
        if self.seed >= 2**63:
            raise ValueError("seed is out of supported range")
        if self.top_k is not None:
            positive("top_k", self.top_k)
        if self.mode == "greedy" and (self.temperature != 1 or self.top_k is not None or self.top_p != 1):
            raise ValueError("greedy accepts no sampling transformations")

    def check_vocab(self, vocabulary):
        if self.top_k is not None and self.top_k > vocabulary:
            raise ValueError("top_k exceeds vocabulary")


def finite_candidates(logits):
    if logits.ndim != 2 or logits.size(-1) < 1 or not logits.is_floating_point():
        raise ValueError("expected floating logits [batch, vocabulary]")
    if (torch.isnan(logits) | torch.isposinf(logits)).any().item() or not logits.isfinite().any(dim=-1).all().item():
        raise ValueError("invalid or empty candidate set")


def probabilities(logits, options):
    finite_candidates(logits)
    options.check_vocab(logits.size(-1))
    if options.mode != "sample":
        raise ValueError("probabilities require sampling mode")
    scores = logits.double() if logits.dtype == torch.float64 else logits.float()
    scores = (scores - scores.amax(dim=-1, keepdim=True)) / max(options.temperature, torch.finfo(scores.dtype).tiny)
    sorted_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
    if options.top_k is not None:
        sorted_scores = sorted_scores[:, :options.top_k]
        indices = indices[:, :options.top_k]
    weights = sorted_scores.softmax(dim=-1)
    if options.top_p < 1:
        cumulative_before = torch.cat((torch.zeros_like(weights[:, :1]), weights.cumsum(dim=-1)[:, :-1]), dim=-1)
        weights = weights.masked_fill(cumulative_before >= options.top_p, 0)
        weights /= weights.sum(dim=-1, keepdim=True)
    return torch.zeros_like(scores).scatter(-1, indices, weights)


def choose(logits, options, rng):
    if options.mode == "greedy":
        finite_candidates(logits)
        return logits.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probabilities(logits, options), 1, generator=rng)


def prompt_ids(tokenizer, text, device):
    return torch.tensor([[BOS, *encode(tokenizer, text)]], dtype=torch.long, device=device)


def validate_request(model, inputs, count, sampling, eos):
    positive("max_new_tokens", count, minimum=0)
    if inputs.ndim != 2 or inputs.dtype != torch.long or min(inputs.shape) < 1:
        raise ValueError("prompts must have shape [B,T] with equal nonzero lengths")
    size = model.config.vocab_size
    if count + inputs.size(1) > model.config.context:
        raise ValueError("prompt and output budget exceed model context")
    sampling.check_vocab(size)
    if eos is not None and (type(eos) is not int or not 0 <= eos < size):
        raise ValueError("invalid EOS id")
    if inputs.device != model.embedding.weight.device:
        raise ValueError("model and generation inputs are on different devices")
    if not ((0 <= inputs) & (inputs < size)).all().item():
        raise ValueError("prompt contains an ID outside the tokenizer vocabulary")


@dataclass
class Generated:
    token_ids: list[list[int]]
    stop_reasons: list[str]
    prompt_tokens: int


class Autoregressive:
    def __init__(self, model, inputs, backend, *, cache=None):
        self.model = model
        self.inputs = inputs
        self.backend = backend
        self.cache = cache
        self.current = inputs

    def logits(self):
        if self.cache is None:
            return self.model(self.current, backend=self.backend, last_only=True)[:, -1]
        return self.model(self.current, backend=self.backend, last_only=True, cache=self.cache)[:, -1]

    def accept(self, next_ids):
        self.current = torch.cat((self.current, next_ids), dim=1) if self.cache is None else next_ids


def token_steps(model, inputs, count, sampling, *, eos=EOS, backend="manual", cache=None, cancelled=None):
    """Yield one per-row list at each real generation step. Finished rows yield None."""
    validate_request(model, inputs, count, sampling, eos)
    training = model.training
    model.eval()
    try:
        stepper = Autoregressive(model, inputs, backend, cache=cache)
        rng = torch.Generator(device=inputs.device).manual_seed(sampling.seed)
        finished = [False] * inputs.size(0)
        for step in range(count):
            if cancelled is not None and cancelled():
                return
            with torch.inference_mode():
                next_ids = choose(stepper.logits(), sampling, rng)
                if eos is not None and any(finished):
                    mask = torch.tensor(finished, device=inputs.device)[:, None]
                    next_ids.masked_fill_(mask, eos)
                ids = next_ids.flatten().tolist()
                rows = [None if done else token for done, token in zip(finished, ids)]
                finished = [done or token == eos for done, token in zip(finished, ids)]
                if not all(finished) and step + 1 < count:
                    stepper.accept(next_ids)
            yield rows
            if all(finished):
                return
    finally:
        model.train(training)


def generate(model, inputs, count, sampling, *, eos=EOS, backend="manual", cache=None):
    new = [[] for _ in range(inputs.size(0))]
    for rows in token_steps(model, inputs, count, sampling, eos=eos, backend=backend, cache=cache):
        for dest, token in zip(new, rows):
            if token is not None:
                dest.append(token)
    reasons = ["eos" if tokens and tokens[-1] == eos else "length" for tokens in new]
    return Generated(new, reasons, inputs.size(1))
