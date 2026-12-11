import argparse
from pathlib import Path

import torch

from tinygpt.config import read_json
from tinygpt.correctness import run_e01, run_e02
from tinygpt.evidence import Run, json_write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol = read_json(Path("configs/experiment_matrix.json"))
    for name, run in (("E01", run_e01), ("E02", run_e02)):
        with Run(args.run_root / name, {"experiment": name, "device": args.device, "protocol": protocol}) as out:
            result = run(protocol, args.device, out)
            json_write(out / "summary.json", result)
            print(name, args.device, result)


if __name__ == "__main__":
    main()
