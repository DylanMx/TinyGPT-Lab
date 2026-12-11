import math

import pytest
import torch
from torch.autograd import gradcheck
from torch.nn import functional as F

from tinygpt.attention import causal_mask, manual_attention
from tinygpt.config import ModelConfig
from tinygpt.model import Rotary, TinyGPT


def test_exact_rectangular_attention_and_mask():
    q = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
    k = torch.ones(1, 1, 4, 2, dtype=q.dtype)
    v = torch.tensor([[[[1., 2.], [2., 4.], [6., 9.], [15., 25.]]]], dtype=q.dtype)
    mask = causal_mask(2, 4, past=2)
    assert mask.tolist() == [[True, True, True, False], [True, True, True, True]]
    expected = torch.stack((v[:, :, :3].mean(dim=-2), v.mean(dim=-2)), dim=-2)
    torch.testing.assert_close(manual_attention(q, k, v, mask), expected)
    assert not torch.allclose(F.scaled_dot_product_attention(q, k, v, is_causal=True), expected)


def test_scaled_attention_gradient():
    torch.manual_seed(2)
    tensors = tuple(torch.randn(1, 1, 3, 4, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert gradcheck(lambda q, k, v: manual_attention(q, k, v, causal_mask(3, 3)), tensors)


def test_rotary_actual_angle_and_ranges():
    rotary = Rotary(2, 4, 10000)
    x = torch.tensor([[[[2., -1.]]]], dtype=torch.float64)
    c, s = math.cos(2), math.sin(2)
    torch.testing.assert_close(rotary.rotate(x, 2), torch.tensor([[[[2*c+s, 2*s-c]]]], dtype=x.dtype))
    with pytest.raises(ValueError, match="positions"):
        rotary.rotate(x, 4)
    with pytest.raises(ValueError, match="even"):
        Rotary(3, 4, 10000)


def test_model_causality_count_tying_and_sdpa():
    torch.manual_seed(21)
    model = TinyGPT(ModelConfig(37, 24, 3, 2, 12)).eval()
    a = torch.tensor([[1, 3, 9, 11, 2], [7, 4, 2, 19, 14]])
    b = a.clone()
    b[:, 3:] = 36
    assert len({id(p) for p in model.parameters()}) == len(list(model.parameters()))
    assert model.embedding.weight is model.lm_head.weight
    assert sum(p.numel() for p in model.parameters()) == model.config.parameter_count
    torch.testing.assert_close(model(a)[:, :3], model(b)[:, :3], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(model(a), model(a, backend="sdpa"), atol=1e-6, rtol=1e-5)
    assert model(a, last_only=True).shape == (2, 1, 37)
    model(a).square().sum().backward()
    assert model.embedding.weight.grad is model.lm_head.weight.grad
    assert model.embedding.weight.grad.norm().item() > 0
