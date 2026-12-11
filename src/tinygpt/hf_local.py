"""Trusted local HF snapshots, verified template boundaries, and real batched generation."""
from dataclasses import dataclass
from hashlib import sha1, sha256
from pathlib import Path
from time import perf_counter

import torch

from .config import read_json
from .evidence import sha256 as file_sha256


def snapshot_identity(root: Path, spec_path: Path):
    spec = read_json(spec_path)
    if spec["schema"] != 1 or spec["license"] != "Apache-2.0":
        raise ValueError("unknown HF snapshot identity or license")
    identities = {}
    for name, required in spec["file_identities"].items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("invalid snapshot member name")
        file = root / name
        if file.stat().st_size != required["bytes"]:
            raise ValueError(f"HF size mismatch: {name}")
        stamp = file_sha256(file)
        if "sha256" in required:
            if stamp != required["sha256"]:
                raise ValueError(f"HF SHA256 mismatch: {name}")
        else:
            blob = sha1(f"blob {required['bytes']}\0".encode("ascii") + file.read_bytes()).hexdigest()
            if blob != required["git_blob"]:
                raise ValueError(f"HF upstream Git blob mismatch: {name}")
        identities[name] = {"bytes": required["bytes"], "sha256": stamp}
    if "model.safetensors" not in identities or "tokenizer.json" not in identities:
        raise ValueError("HF identity must include actual model and tokenizer bytes")
    return {**spec, "verified_files": identities}


def load_pretrained(path, spec_path, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verified = snapshot_identity(path, spec_path)
    model, loading = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, device_map={"": device}, use_safetensors=True,
        local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True, trust_remote_code=False)
    if (any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
        or not tokenizer.chat_template or tokenizer.pad_token_id is None or tokenizer.eos_token_id is None):
        raise ValueError(f"incomplete weight load or chat tokenizer: {loading}")
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != verified["expected_parameters"]:
        raise ValueError("actual pretrained parameter count differs from upstream")
    config = model.config
    meta = {**verified, "class": type(model).__name__, "parameter_count": parameter_count, "device": device,
            "dtype": str(dtype), "layers": config.num_hidden_layers, "heads": config.num_attention_heads,
            "kv_heads": config.num_key_value_heads, "context": config.max_position_embeddings,
            "loading_info": loading, "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id}
    return model.eval(), tokenizer, meta


def template_ids(tokenizer, messages, pending):
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=pending)
    if type(tokens) is not list or not tokens or any(type(token) is not int for token in tokens):
        raise ValueError("expected flat native tokenizer IDs")
    return tokens


def supervised_suffix(prefix, full, eos):
    if not prefix or full[:len(prefix)] != prefix:
        raise ValueError("native chat template did not preserve the assistant boundary")
    suffix = full[len(prefix):]
    if eos not in suffix or suffix.index(eos) == 0:
        raise ValueError("assistant response is empty or lacks its native EOS")
    return suffix[:suffix.index(eos)+1]


def frozen_fingerprint(parameters):
    checksum = sha256()
    for name, tensor in parameters:
        arr = tensor.detach().cpu().contiguous()
        checksum.update(f"{name}:{arr.dtype}:{tuple(arr.shape)}\n".encode("ascii"))
        checksum.update(arr.view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


@dataclass(frozen=True)
class RequestOutput:
    ids: list[int]
    text: str
    stop_reason: str


@torch.inference_mode()
def complete_batch(model, tokenizer, sequences, limit, device, stopping_criteria=None):
    if not sequences or any(not s for s in sequences):
        raise ValueError("empty HF input sequence")
    width = max(len(row) for row in sequences)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if type(eos) is int else set(eos)
    pad = tokenizer.pad_token_id
    tokens = torch.tensor([[pad]*(width-len(row)) + row for row in sequences], device=device)
    mask = torch.tensor([[0]*(width-len(row)) + [1]*len(row) for row in sequences], device=device)
    if limit == 0:
        return [RequestOutput([], "", "length") for _ in sequences], 0.
    started = perf_counter()
    generated = model.generate(input_ids=tokens, attention_mask=mask, max_new_tokens=limit, do_sample=False,
                               temperature=None, top_p=None, top_k=None, use_cache=True,
                               pad_token_id=pad, stopping_criteria=stopping_criteria)
    output = []
    for row in generated[:, width:].tolist():
        stop = "length"
        for i, t in enumerate(row):
            if t in eos_ids:
                row = row[:i+1]
                stop = "eos"
                break
        output.append(RequestOutput(row, tokenizer.decode(row, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False), stop))
    return output, perf_counter() - started
