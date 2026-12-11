import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tinygpt.checkpoint import load_model, save_checkpoint
from tinygpt.config import ModelConfig
from tinygpt.data import DataIdentity
from tinygpt.model import TinyGPT
from tinygpt.training import BatchSequence, TrainConfig, measure, reduced, update_group


def fixture():
    torch.manual_seed(13)
    net = TinyGPT(ModelConfig(24, 16, 2, 1, 8))
    cfg = TrainConfig(13, 9, 60, 4, 2, 2, .001, 0, 3, "fp32", "cpu", clip=10)
    return net, cfg


def forward(model, ids):
    return model(ids)


def test_unequal_microbatch_token_weights_and_tail():
    model, cfg = fixture()
    other = copy.deepcopy(model)
    a = torch.tensor([[1, 4, 5, 7], [1, 3, 19, 4], [1, 6, 4, 7]])
    y = torch.tensor([[4, 5, 7, 2], [3, 19, -100, -100], [6, 4, 7, -100]])
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    alt = torch.optim.SGD(other.parameters(), lr=.1)
    def step(m, o, group):
        return update_group(m, list(m.parameters()), o, torch.amp.GradScaler("cpu", enabled=False),
                            group, cfg, forward)
    one = step(model, opt, [(a, y)])
    split = step(other, alt, [(a[:2], y[:2]), (a[2:], y[2:])])
    assert one["effective_tokens"] == split["effective_tokens"] == 9
    assert split["loss"] == pytest.approx(one["loss"], abs=1e-6)
    for p, q in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
    with pytest.raises(ValueError, match="ignored"):
        step(other, alt, [(a, torch.full_like(y, -100))])
    stream = BatchSequence(list(zip(a, y)), 1, 2, 55)
    assert len(stream.group(1)) == 1


def test_eval_is_nonmutating_and_token_weighted():
    net, _ = fixture()
    net.train()
    a = torch.tensor([[1, 4, 5, 7], [1, 3, 19, 4]])
    y = torch.tensor([[4, 5, 7, 2], [3, -100, -100, -100]])
    before = [p.clone() for p in net.parameters()]
    value, rows = measure(net, list(zip(a, y)), "cpu", 1, forward)
    assert value == reduced(rows)
    assert value["effective_tokens"] == 5
    assert net.training
    assert all(torch.equal(old, p) and p.grad is None for old, p in zip(before, net.parameters()))


def test_checkpoint_tied_and_wrong_identity_fail_closed(tmp_path):
    model, cfg = fixture()
    opt = torch.optim.AdamW(model.parameters())
    scale = torch.amp.GradScaler("cpu", enabled=False)
    identity = DataIdentity("a", "b", 24)
    target = tmp_path / "save"
    save_checkpoint(target, model, identity, cfg, opt, scale, {"update": 0})
    restored, _ = load_model(target, identity)
    assert restored.embedding.weight is restored.lm_head.weight
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="identity"):
        load_model(target, replace(identity, tokenizer_sha256="other"))
    weights = target / "model.safetensors"
    weights.write_bytes(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        load_model(target, identity)
