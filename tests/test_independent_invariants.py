import math

import torch

from tinygpt.attention import CausalAttention, causal_mask, manual_attention


def test_scaled_key_axis_known_values():
    q = torch.tensor([[[[2., 0.], [1., 0.]]]], dtype=torch.float64)
    k = torch.tensor([[[[1., 0.], [0., 0.]]]], dtype=q.dtype)
    v = torch.tensor([[[[5., 0.], [0., 4.]]]], dtype=q.dtype)
    factors = [math.exp(2. / math.sqrt(2)), math.exp(1. / math.sqrt(2))]
    expected = torch.tensor([[[[5*w/(1+w), 4/(1+w)] for w in factors]]], dtype=q.dtype)
    torch.testing.assert_close(manual_attention(q,k,v),expected,atol=1e-10,rtol=1e-8)


def test_split_axes_are_position_and_head():
    attn = CausalAttention(8, 2)
    tensor = torch.arange(24).reshape(1, 3, 8)
    assert attn.split_heads(tensor)[0, 1, 1].tolist() == [12, 13, 14, 15]


def test_half_precision_causal_fill():
    q = torch.zeros(1, 1, 3, 2, dtype=torch.float16)
    v = torch.tensor([1., 2., 8., 10., 30., 100.], dtype=q.dtype).reshape_as(q)
    result = manual_attention(q, q, v, causal_mask(3, 3))
    assert result.isfinite().all()
    assert torch.equal(result[:, :, 0], v[:, :, 0])
