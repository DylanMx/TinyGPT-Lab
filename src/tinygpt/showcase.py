"""Generate from a verified local checkpoint using the production inference path."""
from dataclasses import asdict

import torch

from .cache import KVCache
from .checkpoint import load_model
from .data import identity, load_tokenizer
from .inference import Sampling, generate, prompt_ids


def generate_cli(args):
    torch.set_num_threads(4)
    data_id = identity(args.data)
    model, manifest = load_model(args.checkpoint, data_id, device=args.device)
    model.eval()
    tokenizer = load_tokenizer(args.data / "tokenizer.json", data_id.tokenizer_sha256)
    ids = prompt_ids(tokenizer, args.prompt, args.device)
    opt = Sampling(args.mode, args.temperature, args.top_k, args.top_p, args.seed)
    cache = None if args.cache == "none" else KVCache(model, args.cache, 1, ids.size(1) + args.new)
    result = generate(model, ids, args.new, opt, backend=args.backend, cache=cache)
    return {"input_tokens": result.prompt_tokens, "new_tokens": len(result.token_ids[0]),
            "stop_reason": result.stop_reasons[0], "token_ids": result.token_ids[0],
            "text": tokenizer.decode(result.token_ids[0], skip_special_tokens=True),
            "checkpoint_sha256": manifest["files"]["model.safetensors"],
            "model_id": "tinygpt-main", "backend": args.backend, "cache": args.cache,
            "device": args.device, "precision": "float32", "sampling": asdict(opt)}
