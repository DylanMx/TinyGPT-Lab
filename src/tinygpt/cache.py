"""Request-local KV storage with an atomic valid prefix across decoder layers."""
from contextlib import contextmanager
from functools import partial

import torch

from .config import positive


class KVCache:
    """K is stored after RoPE. V is stored at the projected, unrotated value."""
    def __init__(self, model, policy, batch, capacity, max_bytes=256 * 1024**2):
        if policy not in ("dynamic", "static"):
            raise ValueError("unknown cache strategy")
        positive("cache batch", batch)
        positive("cache capacity", capacity)
        positive("cache budget", max_bytes)
        cfg = model.config
        if capacity > cfg.context:
            raise ValueError("cache capacity exceeds model context")
        weight = model.embedding.weight
        shape = (batch, cfg.n_heads, capacity, cfg.head_dim)
        bytes_at_capacity = 2 * cfg.n_layers * batch * capacity * cfg.d_model * weight.element_size()
        if bytes_at_capacity > max_bytes:
            raise ValueError("cache capacity exceeds the configured byte budget")
        self.owner = model
        self.revision = model.cache_revision
        self.policy = policy
        self.shape = shape
        self.capacity = capacity
        self.dtype = weight.dtype
        self.device = weight.device
        self.bytes_at_capacity = bytes_at_capacity
        self.valid = 0
        self.invalid = False
        self.busy = False
        self._layers = [None for _ in model.blocks]
        if policy == "static":
            self._layers = [(torch.empty(shape, device=self.device, dtype=self.dtype),
                             torch.empty(shape, device=self.device, dtype=self.dtype)) for _ in model.blocks]

    def _check(self, model):
        weight = model.embedding.weight
        if self.invalid or self.busy:
            raise ValueError("cache is invalid or already in use")
        if self.owner is not model or self.revision != model.cache_revision or (
            self.device != weight.device or self.dtype != weight.dtype
        ):
            raise ValueError("cache was created for a different model, revision, device or dtype")

    def reset(self):
        self._check(self.owner)
        if self.policy == "dynamic":
            self._layers[:] = [None] * len(self._layers)
        self.valid = 0

    def prefix(self, layer):
        self._check(self.owner)
        pair = self._layers[layer]
        if pair is None:
            return None
        return tuple(tensor[:, :, :self.valid] for tensor in pair)

    def _append(self, layer, start, stop, k, v):
        expected = (self.shape[0], self.shape[1], stop-start, self.shape[3])
        if any(t.shape != expected or t.device != self.device or t.dtype != self.dtype for t in (k, v)):
            raise ValueError("projected tensor is incompatible with cache dtype/device or shape")
        storage = self._layers[layer]
        if self.policy == "static":
            pk, pv = storage
            pk[:, :, start:stop].copy_(k)
            pv[:, :, start:stop].copy_(v)
            return pk[:, :, :stop], pv[:, :, :stop]
        if storage is not None:
            pk, pv = storage
            k = torch.cat((pk, k), dim=2)
            v = torch.cat((pv, v), dim=2)
        self._layers[layer] = (k, v)
        return k, v

    @contextmanager
    def advance(self, model, ids):
        self._check(model)
        if model.training or torch.is_grad_enabled() or torch.is_autocast_enabled(self.device.type):
            raise ValueError("cache requires eval with gradients and autocast disabled")
        if ids.shape[0] != self.shape[0] or ids.device != self.device:
            raise ValueError("request batch/device does not match cache")
        start, stop = self.valid, self.valid + ids.size(1)
        if stop > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        for pair in self._layers:
            target_length = self.capacity if self.policy == "static" else start
            if pair is None:
                if target_length != 0:
                    raise ValueError("incompatible empty cache layer")
                continue
            expected = (self.shape[0], self.shape[1], target_length, self.shape[3])
            if any(t.shape != expected or t.device != self.device or t.dtype != self.dtype for t in pair):
                raise ValueError("inconsistent layer KV storage")
        self.busy = True
        try:
            yield start, stop, lambda layer: partial(self._append, layer, start, stop)
        except BaseException:
            self.invalid = True
            self._layers.clear()
            raise
        else:
            self.valid = stop
        finally:
            self.busy = False
