"""Scaled dot-product attention and explicit absolute-position masks."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import positive


def causal_mask(q_len, k_len, past=0, *, device=None):
    positive("q_len", q_len)
    positive("k_len", k_len)
    positive("past", past, minimum=0)
    if past + q_len != k_len:
        raise ValueError("expected k_len == past + q_len")
    query = torch.arange(past, k_len, device=device)[:, None]
    keys = torch.arange(k_len, device=device)[None, :]
    return keys <= query


def attention_scores(q, k):
    return q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))


def attention_probabilities(scores, allowed):
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
        # Rectangular causal masks always have a valid key in every row.
    accumulator = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
    return scores.softmax(dim=-1, dtype=accumulator).to(scores.dtype)


def manual_attention(q, k, v, allowed=None, dropout=0.0):
    probabilities = attention_probabilities(attention_scores(q, k), allowed)
    return F.dropout(probabilities, p=dropout, training=dropout > 0) @ v


class CausalAttention(nn.Module):
    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        positive("width", width)
        positive("heads", heads)
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, allowed, *, backend="manual", causal=False, rotary=None, update=None):
        q, k, v = (self.split_heads(projection(x)) for projection in (self.q, self.k, self.v))
        if rotary is not None:
            q, k = rotary(q), rotary(k)
        if update is not None:
            k, v = update(k, v)
        dropout = self.dropout if self.training else 0.0
        if backend == "sdpa":
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                                    is_causal=causal, dropout_p=dropout)
        elif backend == "manual":
            if causal:
                raise ValueError("manual attention requires an explicit causal mask")
            result = manual_attention(q, k, v, allowed, dropout)
        else:
            raise ValueError("unknown attention backend")
        return self.o(result.transpose(1, 2).reshape_as(x))
