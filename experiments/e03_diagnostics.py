"""Real optimizer updates on controlled CPU data, followed by exact resume."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from tinygpt.checkpoint import read_manifest, restore_training, save_checkpoint
from tinygpt.config import ModelConfig, read_json
from tinygpt.evidence import Run, csv_write, json_write
from tinygpt.model import TinyGPT
from tinygpt.training import BatchSequence, TrainConfig, lr_for, measure, seed_all, update_group


def forward(model, x):
    return model(x)


def take_step(model, optimizer, scaler, cfg, group, index):
    optimizer.param_groups[0]["lr"] = lr_for(index, cfg)
    return update_group(model, list(model.parameters()), optimizer, scaler, group, cfg, forward)


def fixture(seed, examples):
    g = torch.Generator().manual_seed(seed)
    data = []
    for _ in range(examples):
        start = int(torch.randint(0, 11, (), generator=g))
        stride = int(torch.randint(1, 4, (), generator=g))
        ids = (start + torch.arange(13) * stride) % 11 + 4
        data.append((ids[:-1], ids[1:]))
    return data


def state_max(a, b):
    if isinstance(a, torch.Tensor):
        return (a - b).abs().max().item()
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max([state_max(a[k], b[k]) for k in a], default=0.)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max([state_max(x, y) for x, y in zip(a, b)], default=0.)
    assert a == b
    return 0.


def run(output):
    torch.set_num_threads(2)
    protocol = read_json(Path("configs/experiment_matrix.json"))["E03"]["synthetic"]
    cfg = TrainConfig(protocol["seed"], protocol["max_steps"], 120, 12, 8, 1,
                      .008, 0, 30, "fp32", "cpu", backend="manual")
    model_cfg = ModelConfig(20, 32, 4, 2, 16)
    with Run(output, {"experiment": "E03a/b/resume", **asdict(cfg)}) as out:
        reports = {}
        for kind, training, valid in (("single_batch", fixture(9, 8), fixture(9, 8)),
                                      ("periodic", fixture(19, 64), fixture(221, 32))):
            seed_all(cfg.seed)
            model = TinyGPT(model_cfg)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            stream = BatchSequence(training, cfg.microbatch, cfg.accumulate, cfg.seed)
            initial = measure(model, valid, "cpu", 8, forward, correctness=True)[0]
            trace = []
            for n in range(cfg.updates):
                trace.append(dict(take_step(model, optimizer, scaler, cfg, stream.group(n), n), update=n+1))
            final, raw = measure(model, valid, "cpu", 8, forward, correctness=True)
            reports[kind] = {"initial": initial, "final": final, "updates": cfg.updates}
            csv_write(out / f"{kind}-steps.csv", trace)
            csv_write(out / f"{kind}-validation.csv", raw)
        json_write(out / "learning.json", reports)
        single = reports["single_batch"]["final"]
        if not (single["loss"] < protocol["loss_below"] and single["token_accuracy"] > protocol["accuracy_above"]
                and reports["periodic"]["final"]["loss"] < reports["periodic"]["initial"]["loss"]):
            raise AssertionError("synthetic learning threshold was not reached")

        seed_all(cfg.seed)
        with_dropout = ModelConfig(20, 32, 4, 2, 16, dropout=.10)
        base = TinyGPT(with_dropout)
        opt = torch.optim.AdamW(base.parameters(), lr=cfg.learning_rate)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        stream = BatchSequence(fixture(19, 19), 8, 1, cfg.seed)
        tokens = 0
        for n in range(3):
            tokens += take_step(base, opt, scaler, cfg, stream.group(n), n)["effective_tokens"]
        checkpoint = out / "resume-reference"
        save_checkpoint(checkpoint, base, None, cfg, opt, scaler,
                        {"update": 3, "attempt": 3, "seen_tokens": tokens,
                         "next_indices": stream.indices(3)})
        wanted = [take_step(base, opt, scaler, cfg, stream.group(n), n) for n in (3, 4)]
        resumed = TinyGPT(with_dropout)
        opt2 = torch.optim.AdamW(resumed.parameters(), lr=cfg.learning_rate)
        scaler2 = torch.amp.GradScaler("cpu", enabled=False)
        progress = restore_training(checkpoint, resumed, None, cfg, opt2, scaler2)
        replay = BatchSequence(fixture(19, 19), 8, 1, cfg.seed)
        got = [take_step(resumed, opt2, scaler2, cfg, replay.group(n), n) for n in (3, 4)]
        result = {"weight_max_abs": state_max(base.state_dict(), resumed.state_dict()),
                  "optimizer_state_max_abs": state_max(opt.state_dict(), opt2.state_dict()),
                  "loss_max_abs": max(abs(a["loss"]-b["loss"]) for a, b in zip(wanted, got)),
                  "same_next_sample_indices": progress["next_indices"] == replay.indices(3),
                  "same_lr": opt.param_groups[0]["lr"] == opt2.param_groups[0]["lr"],
                  "checkpoint": read_manifest(checkpoint, training=True)["files"]}
        json_write(out / "resume.json", result)
        if not result["same_next_sample_indices"] or not result["same_lr"] or any(
            result[k] != 0 for k in ("weight_max_abs", "optimizer_state_max_abs", "loss_max_abs")
        ):
            raise AssertionError("resume diverged")
        print(reports, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    run(p.parse_args().run)
