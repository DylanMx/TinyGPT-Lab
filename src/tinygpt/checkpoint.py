"""Content-addressed safe tensors and exact local optimizer-boundary recovery."""
from dataclasses import asdict
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from .config import ModelConfig, read_json
from .evidence import json_write, sha256
from .model import TinyGPT

FILES = {"model.safetensors", "state.pt"}


def rng_state():
    kind, keys, position, flag, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), position, flag, cached),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state["python"])
    kind, keys, position, flag, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, flag, cached))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def model_tensors(model):
    return {name: parameter.detach().cpu().contiguous() for name, parameter in model.state_dict().items()
            if name != "lm_head.weight"}


def save_checkpoint(path, model, identity, train_config, optimizer, scaler, progress):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=path.parent, prefix=f".{path.name}.pending-"))
    weights = staging / "model.safetensors"
    save_file(model_tensors(model), str(weights))
    state = staging / "state.pt"
    torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state()}, state)
    for file in (weights, state):
        with file.open("rb+") as handle:
            os.fsync(handle.fileno())
    manifest = {"schema": 1, "model": asdict(model.config), "data": asdict(identity) if identity else None,
                "training": asdict(train_config), "progress": progress, "torch_version": torch.__version__,
                "files": {file.name: sha256(file) for file in (weights, state)}}
    json_write(staging / "checkpoint.json", manifest)
    staging.rename(path)
    return manifest


def read_manifest(path, identity=None, *, training=False):
    manifest = read_json(path / "checkpoint.json")
    if manifest["schema"] != 1 or set(manifest["files"]) != FILES:
        raise ValueError("unsupported checkpoint schema or file list")
    if identity is not None and manifest["data"] != asdict(identity):
        raise ValueError("checkpoint/tokenizer/manifest identity mismatch")
    for name, digest in manifest["files"].items():
        if not training and name == "state.pt":
            continue
        if sha256(path / name) != digest:
            raise ValueError(f"checkpoint checksum mismatch: {name}")
    return manifest


def restore_weights(model, file):
    weights = load_file(str(file), device="cpu")
    required = set(model.state_dict()) - {"lm_head.weight"}
    if set(weights) != required:
        raise ValueError("unsupported checkpoint model tensor set")
    expected = model.state_dict()
    for name, tensor in weights.items():
        if tensor.shape != expected[name].shape or not tensor.is_floating_point():
            raise ValueError(f"invalid checkpoint tensor: {name}")
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing != ["lm_head.weight"] or unexpected or model.lm_head.weight is not model.embedding.weight:
        raise ValueError("failed to restore tied checkpoint")


def load_model(path, identity=None, *, device="cpu", dtype=torch.float32):
    manifest = read_manifest(path, identity)
    model = TinyGPT(ModelConfig(**manifest["model"]))
    restore_weights(model, path / "model.safetensors")
    return model.to(device=device, dtype=dtype), manifest


def restore_training(path, model, identity, config, optimizer, scaler):
    manifest = read_manifest(path, identity, training=True)
    if manifest["training"] != asdict(config) or manifest["model"] != asdict(model.config):
        raise ValueError("checkpoint configuration does not match the requested training run")
    if manifest["torch_version"] != torch.__version__:
        raise ValueError("exact resume requires the original PyTorch version")
    restore_weights(model, path / "model.safetensors")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    return manifest["progress"]
