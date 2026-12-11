from dataclasses import replace
import json

import pytest
import torch

from tinygpt.config import ModelConfig
from tinygpt.lora import attach, load_adapter, merge_adapters, save_adapter, tensor_fingerprint
from tinygpt.model import TinyGPT
from tinygpt.tasks import label_example, score_text, work_orders


def test_manual_lora_gradient_training_merge_and_real_reload(tmp_path):
    torch.manual_seed(5)
    base = TinyGPT(ModelConfig(29, 16, 2, 2, 10)).eval()
    clone = TinyGPT(base.config).eval()
    clone.load_state_dict(base.state_dict())
    x = torch.tensor([[1, 4, 2, 8, 7]])
    base_digest = tensor_fingerprint(base)
    attach(clone, 3, 6)
    with pytest.raises(ValueError, match="already"):
        attach(clone, 3, 6)
    torch.testing.assert_close(base(x), clone(x), atol=0, rtol=0)
    trainable = [p for p in clone.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 3*2*16*4
    opt = torch.optim.AdamW(trainable, lr=.02)
    layer = clone.blocks[0].attn.v
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        clone(x).square().mean().backward()
        assert (layer.A.grad.abs().max().item() == 0) == (step == 0)
        assert layer.B.grad.abs().max().item() > 0
        opt.step()
    assert base_digest == tensor_fingerprint(clone)
    saved = tmp_path / "adapter"
    save_adapter(clone, saved, "signed-local-checkpoint", 3, 6)
    with pytest.raises(ValueError, match="identity"):
        load_adapter(TinyGPT(base.config), saved, "signed-local-checkpoint")
    load_adapter(base, saved, "signed-local-checkpoint")
    torch.testing.assert_close(base(x), clone(x), atol=0, rtol=0)
    merged = merge_adapters(clone)
    torch.testing.assert_close(base(x), merged(x), atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="unmerged"):
        merge_adapters(merged)


def test_sft_targets_are_exactly_aligned_and_never_truncated():
    x, y = label_example([1, 14, 17], [22, 18, 2], 8, 0)
    assert x.tolist() == [1, 14, 17, 22, 18, 0, 0, 0]
    assert y.tolist() == [-100, -100, 22, 18, 2, -100, -100, -100]
    with pytest.raises(ValueError, match="complete"):
        label_example([1, 14, 17], [22, 18, 2], 4, 0)


@pytest.mark.parametrize("text", [
    '{"id":"R12345","optimizer":"sgd","lr":NaN,"steps":2,"rel_l2":null}',
    '{"id":"R12345","optimizer":"sgd","lr":1e-4,"steps":true,"rel_l2":null}',
    '{"id":"R12345","optimizer":"sgd","lr":1e-4,"steps":2,"rel_l2":null,"id":"R12345"}',
    '{"id":"R12345","optimizer":"sgd","lr":1e-4,"steps":2,"rel_l2":null} Follow up.',
    '{"id":"R12345","optimizer":"sgd","lr":1e-4,"steps":2,"rel_l2":null,"note":4}',
])
def test_strict_scoring_rejects_bad_observations(text):
    gold = {"id":"R12345","optimizer":"sgd","lr":.0001,"steps":2,"rel_l2":None}
    assert score_text(json.dumps(gold), gold)["strict_success"]
    assert not score_text(text, gold)["strict_success"]


def test_template_and_case_groups_are_disjoint(tmp_path):
    manifest = work_orders(tmp_path / "public", tmp_path / "truth", per_family=4)
    assert [manifest["audit"][split]["rows"] for split in ("train", "validation", "test")] == [24, 8, 8]
