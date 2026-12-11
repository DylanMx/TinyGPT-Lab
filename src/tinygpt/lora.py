"""Manual LoRA over the trained local TinyGPT, with strict adapter identity."""
import copy
import hashlib
import math
from pathlib import Path
import tempfile

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .config import positive, read_json, real
from .evidence import json_write, sha256


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        positive("rank", rank)
        real("alpha", alpha, 0, 1e5, open_low=True)
        if not isinstance(base, nn.Linear) or base.bias is not None:
            raise ValueError("expected a biasless Linear")
        if rank > min(base.in_features, base.out_features):
            raise ValueError("rank exceeds layer dimensions")
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)


def targets(model):
    return [f"blocks.{index}.attn.{key}" for index in range(len(model.blocks)) for key in ("q", "v")]


def attach(model, rank, alpha):
    parents = [block.attn for block in model.blocks]
    if any(not isinstance(getattr(attn, name), nn.Linear) for attn in parents for name in ("q", "v")):
        raise ValueError("LoRA targets are already adapted or are incompatible")
    positive("rank", rank)
    if rank > model.config.d_model:
        raise ValueError("LoRA rank exceeds width")
    real("alpha", alpha, 0, 1e5, open_low=True)
    model.requires_grad_(False)
    model.cache_revision += 1
    for attn in parents:
        for key in ("q", "v"):
            setattr(attn, key, LoRALinear(getattr(attn, key), rank, alpha))
    return model


def adapter_modules(model):
    return {name: submodule for name, submodule in model.named_modules() if isinstance(submodule, LoRALinear)}


def tensor_fingerprint(model):
    adapters = adapter_modules(model)
    replacements = {f"{name}.base.weight": f"{name}.weight" for name in adapters}
    excluded = {f"{name}.{key}" for name in adapters for key in ("A", "B")}
    tensors = {replacements.get(name, name): tensor for name, tensor in model.state_dict().items()
               if name not in excluded and name != "lm_head.weight"}
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        array = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode("ascii"))
        digest.update(array.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def adapter_tensors(model):
    return {f"{name}.{key}": getattr(module, key).detach().cpu().contiguous()
            for name, module in adapter_modules(model).items() for key in ("A", "B")}


def save_adapter(model, path, base_hash, rank, alpha):
    if path.exists():
        raise FileExistsError(path)
    tensors = adapter_tensors(model)
    if not tensors:
        raise ValueError("no adapter to save")
    path.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="adapter-pending-", dir=path.parent))
    file = folder / "adapter.safetensors"
    save_file(tensors, str(file))
    meta = {"schema": 1, "base_checkpoint_sha256": base_hash, "base_tensor_sha256": tensor_fingerprint(model),
            "target_names": list(adapter_modules(model)), "rank": rank, "alpha": alpha,
            "adapter_sha256": sha256(file), "dtype": str(next(iter(tensors.values())).dtype)}
    json_write(folder / "adapter.json", meta)
    folder.rename(path)
    return meta


def load_adapter(model, path, base_hash):
    meta = read_json(path / "adapter.json")
    if meta["schema"] != 1 or meta["base_checkpoint_sha256"] != base_hash or meta["base_tensor_sha256"] != tensor_fingerprint(model):
        raise ValueError("adapter base identity mismatch")
    file = path / "adapter.safetensors"
    if meta["adapter_sha256"] != sha256(file) or meta["target_names"] != targets(model):
        raise ValueError("adapter files or targets do not match")
    tensors = load_file(str(file))
    rank = meta["rank"]
    names = targets(model)
    width = model.config.d_model
    expected = {f"{name}.{key}": shape for name in names for key, shape in (("A", (rank, width)), ("B", (width, rank)))}
    if set(expected) != set(tensors) or any(
        tensors[key].shape != shape or str(tensors[key].dtype) != meta["dtype"]
        or not tensors[key].is_floating_point() or not torch.isfinite(tensors[key]).all()
        for key, shape in expected.items()
    ):
        raise ValueError("adapter tensor shapes, dtype or contents do not match")
    attach(model, rank, meta["alpha"])
    with torch.no_grad():
        for name, module in adapter_modules(model).items():
            module.A.copy_(tensors[f"{name}.A"])
            module.B.copy_(tensors[f"{name}.B"])
    return model


@torch.no_grad()
def merge_adapters(model):
    if model.training or not adapter_modules(model):
        raise ValueError("merge requires an unmerged adapter model in eval mode")
    cloned = copy.deepcopy(model)
    for name, module in adapter_modules(cloned).items():
        parent, leaf = name.rsplit(".", 1)
        module.base.weight.add_((module.B @ module.A) * module.scale)
        setattr(cloned.get_submodule(parent), leaf, module.base)
    cloned.cache_revision += 1
    return cloned
