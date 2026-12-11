"""Pre-LN Decoder-only Transformer, adjacent-pair RoPE and tied vocabulary head."""
from functools import partial

import torch
from torch import nn

from .attention import CausalAttention, causal_mask
from .config import ModelConfig


class Rotary(nn.Module):
    def __init__(self, head_dim, context, base):
        super().__init__()
        if head_dim < 2 or head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        frequency = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angle = torch.arange(context, dtype=torch.float64)[:, None] * frequency
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def rotate(self, x, start):
        stop = start + x.size(-2)
        if type(start) is not int or start < 0 or stop > self.cos.shape[0] or x.size(-1) != 2 * self.cos.shape[1]:
            raise ValueError("invalid RoPE positions or head shape")
        cos = self.cos[start:stop].to(dtype=x.dtype)
        sin = self.sin[start:stop].to(dtype=x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.norm_attention = nn.LayerNorm(d)
        self.attn = CausalAttention(d, config.n_heads, config.dropout)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x, allowed, **options):
        x = x + self.residual_dropout(self.attn(self.norm_attention(x), allowed, **options))
        return x + self.residual_dropout(self.ffn(self.norm_ffn(x)))


class TinyGPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.rotary = Rotary(config.head_dim, config.context, config.rope_base)
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.cache_revision = 0
        for weight in self.parameters():
            if weight.ndim == 2:
                nn.init.normal_(weight, std=0.02)

    def load_state_dict(self, *args, **kwargs):
        self.cache_revision += 1
        return super().load_state_dict(*args, **kwargs)

    def train(self, mode=True):
        if mode and not self.training:
            self.cache_revision += 1
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.cache_revision += 1
        return super()._apply(fn, recurse)

    def forward(self, ids, *, backend="manual", last_only=False, cache=None):
        if ids.ndim != 2 or ids.dtype != torch.long or min(ids.shape) < 1:
            raise ValueError("input IDs must be nonempty int64 [batch, time]")
        if ids.device != self.embedding.weight.device:
            raise ValueError("input IDs and model must be on the same device")
        length = ids.shape[1]
        if length > self.config.context:
            raise ValueError("input exceeds model context")
        if backend not in ("manual", "sdpa"):
            raise ValueError("unknown attention backend")
        if cache is None:
            return self._forward(ids, backend, last_only, 0, length)
        with cache.advance(self, ids) as (past, stop, update):
            return self._forward(ids, backend, last_only, past, stop, update)

    def _forward(self, ids, backend, last_only, past, stop, update=None):
        length = ids.size(1)
        use_square_sdpa = backend == "sdpa" and past == 0
        # A single query at the right boundary sees the entire prefix.
        allowed = None if use_square_sdpa or length == 1 else causal_mask(length, stop, past, device=ids.device)
        x = self.embedding(ids)
        rotary = partial(self.rotary.rotate, start=past)
        for layer, block in enumerate(self.blocks):
            x = block(x, allowed, backend=backend, causal=use_square_sdpa, rotary=rotary,
                      update=update(layer) if update is not None else None)
        if last_only:
            x = x[:, -1:]
        return self.lm_head(self.norm(x))
