"""Explicit GPU validation of both finite and GradScaler-skipped FP16 updates."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from tinygpt.evidence import Run, json_write
from tinygpt.training import TrainConfig, update_group


def main():
    parser = ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with Run(args.run, {"experiment": "CUDA FP16 optimizer/scaler", "device":"cuda"}) as folder:
        cfg = TrainConfig(1, 2, 60, 1, 2, 1, .1, 0, 1, "fp16", "cuda")
        model = torch.nn.Linear(1, 2, bias=False, device="cuda")
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        group = [(torch.full((2, 1), 200, dtype=torch.long), torch.zeros(2, dtype=torch.long))]
        forward = lambda network, x: network(x.float())
        before = model.weight.detach().clone()
        bad = torch.amp.GradScaler("cuda", init_scale=65536)
        skipped = update_group(model, list(model.parameters()), optimizer, bad, group, cfg, forward)
        unchanged = torch.equal(before, model.weight)
        good = torch.amp.GradScaler("cuda", init_scale=32)
        accepted = update_group(model, list(model.parameters()), optimizer, good, group, cfg, forward)
        changed = not torch.equal(before, model.weight)
        report = {"overflow": skipped, "overflow_scale_after": bad.get_scale(), "unchanged": unchanged,
                  "finite": accepted, "changed": changed, "device": torch.cuda.get_device_name()}
        json_write(folder / "summary.json", report)
        if skipped["updated"] or not unchanged or bad.get_scale() != 32768 or not accepted["updated"] or not changed:
            raise AssertionError("GradScaler did not distinguish an overflow and finite update")
        print(report)


if __name__ == "__main__":
    main()
