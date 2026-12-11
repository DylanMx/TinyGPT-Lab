"""Strict, portable configurations shared by CLI and checkpoint readers."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


def positive(name: str, value: int, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def real(name, value, low, high, *, open_low=False, open_high=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high or (open_low and value == low) or (open_high and value == high):
        raise ValueError(f"{name} outside its valid range")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def bad_constant(token):
    raise ValueError(f"invalid JSON number: {token}")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs,
                      parse_constant=bad_constant)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    context: int
    dropout: float = 0.0
    rope_base: float = 10000.0

    def __post_init__(self):
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "context"):
            positive(name, getattr(self, name))
        if self.vocab_size < 4 or self.d_model % (2 * self.n_heads):
            raise ValueError("need four vocabulary IDs and an even integral head dimension")
        real("dropout", self.dropout, 0, 1, open_high=True)
        real("rope_base", self.rope_base, 1, 10**12, open_low=True)

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @property
    def parameter_count(self):
        d = self.d_model
        return self.vocab_size * d + self.n_layers * (12 * d * d + 4 * d) + 2 * d
