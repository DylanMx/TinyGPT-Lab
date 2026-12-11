"""Local CLI. Heavy operations are loaded only by their explicit command."""
import argparse
import json
from pathlib import Path
import sys

from .evidence import inspect_env, json_write


def inspect(args):
    record = inspect_env(args.cuda)
    if args.output:
        json_write(args.output, record)
    return record


def prepare_data(args):
    from .data import prepare
    result = prepare(args.raw, args.corpus, args.output, args.vocab)
    return {"tokenizer": result["tokenizer"], "cross_split": result["cross_split_check"],
            "splits": {key: {k: v for k, v in item.items() if k != "articles"}
                       for key, item in result["splits"].items()}}


def train(args):
    from .train_core import train_cli
    return train_cli(args)


def evaluate(args):
    from .train_core import evaluate_cli
    return evaluate_cli(args)


def generate(args):
    from .showcase import generate_cli
    return generate_cli(args)


def benchmark(args):
    from .benchmark import bench_cli
    return bench_cli(args)


def lora(args):
    from .lora_experiment import e07_cli
    return e07_cli(args)


def hf_sft(args):
    from .hf_sft import hf_cli
    return hf_cli(args)


def serve(args):
    from .serving import serve_cli
    return serve_cli(args)


def demo(args):
    from .data import small_bpe, small_encode
    merges = small_bpe(["aa", "ab"], 2)
    return {"example": "character BPE", "merges": merges, "aa": small_encode("aa", merges)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tinygpt")
    parser.set_defaults(handler=demo)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("demo")
    cmd = commands.add_parser("inspect-env")
    cmd.add_argument("--cuda", action="store_true")
    cmd.add_argument("--output", type=Path)
    cmd.set_defaults(handler=inspect)
    cmd = commands.add_parser("prepare-data")
    cmd.add_argument("--raw", default=Path("data/raw/wikitext2"), type=Path)
    cmd.add_argument("--corpus", default=Path("configs/corpus.json"), type=Path)
    cmd.add_argument("--output", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--vocab", default=4096, type=int)
    cmd.set_defaults(handler=prepare_data)
    cmd = commands.add_parser("train")
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--model", default=Path("configs/main.json"), type=Path)
    cmd.add_argument("--training", type=Path, required=True)
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--artifacts", type=Path, required=True)
    cmd.add_argument("--resume", type=Path)
    cmd.add_argument("--stop-after", type=int)
    cmd.set_defaults(handler=train)
    cmd = commands.add_parser("evaluate")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--split", choices=("validation", "test"), required=True)
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd.add_argument("--run", type=Path, required=True)
    cmd.set_defaults(handler=evaluate)
    cmd = commands.add_parser("generate")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--new", type=int, default=32)
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd.add_argument("--mode", choices=("greedy", "sample"), default="greedy")
    cmd.add_argument("--backend", choices=("manual", "sdpa"), default="manual")
    cmd.add_argument("--cache", choices=("none", "dynamic", "static"), default="none")
    cmd.add_argument("--temperature", type=float, default=1.0)
    cmd.add_argument("--top-k", type=int)
    cmd.add_argument("--top-p", type=float, default=1.0)
    cmd.add_argument("--seed", type=int, default=117)
    cmd.set_defaults(handler=generate)
    cmd = commands.add_parser("benchmark")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--protocol", default=Path("configs/experiment_matrix.json"), type=Path)
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--performance", action="store_true")
    cmd.set_defaults(handler=benchmark)
    cmd = commands.add_parser("lora")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--config", default=Path("configs/lora_r2.json"), type=Path,
                     help="experiment config (default: configs/lora_r2.json, width 224)")
    cmd.add_argument("--tasks", default=Path("data/work_orders/tinygpt/inputs"), type=Path)
    cmd.add_argument("--truth", default=Path("data/work_orders/tinygpt/gold"), type=Path)
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--artifacts", type=Path, required=True)
    cmd.set_defaults(handler=lora)
    cmd = commands.add_parser("hf-sft")
    cmd.add_argument("--model", default=Path("artifacts/hf/qwen"), type=Path)
    cmd.add_argument("--identity", default=Path("configs/hf_qwen_identity.json"), type=Path)
    cmd.add_argument("--config", default=Path("configs/hf_sft.json"), type=Path)
    cmd.add_argument("--tasks", default=Path("data/work_orders/qwen/inputs"), type=Path)
    cmd.add_argument("--truth", default=Path("data/work_orders/qwen/gold"), type=Path)
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--artifacts", type=Path, required=True)
    cmd.set_defaults(handler=hf_sft)
    cmd = commands.add_parser("serve")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--data", default=Path("data/prepared/wikitext2"), type=Path)
    cmd.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    cmd.add_argument("--port", type=int, default=8765)
    cmd.add_argument("--waiting", type=int, default=2)
    cmd.add_argument("--deadline", type=float, default=30.)
    cmd.add_argument("--benchmark", type=Path, default=Path("docs/figures/e05_e06_cuda.png"))
    cmd.add_argument("--hf-spec", type=Path)
    cmd.add_argument("--hf-snapshot", type=Path)
    cmd.add_argument("--hf-adapter", type=Path)
    cmd.set_defaults(handler=serve)
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
