from dataclasses import replace

import pytest
import torch

from tinygpt.config import ModelConfig
from tinygpt.inference import Sampling, choose, generate, probabilities
from tinygpt.model import TinyGPT


def test_top_p_keeps_crossing_token_and_top_k_before_top_p():
    p = torch.tensor([[.50, .25, .15, .10]], dtype=torch.float64)
    logits = p.log()
    options = Sampling("sample", top_p=.6, top_k=3)
    expected = torch.tensor([[2/3, 1/3, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(probabilities(logits, options), expected)
    torch.testing.assert_close(probabilities(logits, replace(options, top_k=None, top_p=1)), p)


def test_deterministic_tie_and_invalid_logits():
    logits = torch.tensor([[12., 12., float("-inf")], [1., 0., -1.]])
    options = Sampling("sample", top_k=1, top_p=1., temperature=.01)
    assert probabilities(logits, options).tolist() == [[1.0, 0.0, 0.0]] * 2
    for scores in (torch.full((1, 3), float("-inf")), logits + float("inf"), logits * float("nan")):
        with pytest.raises(ValueError, match="candidate"):
            probabilities(scores, options)
    with pytest.raises(ValueError, match="vocabulary"):
        probabilities(logits, replace(options, top_k=4))
    with pytest.raises(ValueError, match="temperature"):
        Sampling("sample", temperature=0.)
    with pytest.raises(ValueError, match="greedy"):
        Sampling(top_p=.8)


def test_real_generation_stops_and_returns_only_new_tokens():
    torch.manual_seed(2)
    net = TinyGPT(ModelConfig(31, 16, 2, 1, 12, dropout=.3)).train()
    ids = torch.tensor([[1, 7, 9], [4, 5, 12]])
    opt = Sampling("sample", top_k=11, seed=20)
    first = generate(net, ids, 5, opt, eos=None)
    second = generate(net, ids, 5, opt, eos=None)
    assert first == second and net.training
    assert len(first.token_ids[0]) == 5 and first.prompt_tokens == 3
    assert generate(net, ids, 0, opt).token_ids == [[], []]
    greedy = generate(net, ids, 1, Sampling(), eos=None)
    a = greedy.token_ids[0][0]
    result = generate(net, ids, 3, Sampling(), eos=a)
    assert result.stop_reasons[0] == "eos" and result.token_ids[0] == [a]
    assert result.token_ids[1][0] == greedy.token_ids[1][0]
    with pytest.raises(ValueError, match="context"):
        generate(net, ids, 10, opt)
    with pytest.raises(ValueError, match="vocabulary"):
        generate(net, torch.tensor([[31]]), 1, opt)
