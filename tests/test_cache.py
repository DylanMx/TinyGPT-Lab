import pytest
import torch

from tinygpt.cache import KVCache
from tinygpt.config import ModelConfig
from tinygpt.inference import Sampling, generate
from tinygpt.model import TinyGPT


def tiny():
    torch.manual_seed(812)
    return TinyGPT(ModelConfig(31, 24, 3, 2, 16)).eval()


@torch.inference_mode()
@pytest.mark.parametrize("backend", ["manual", "sdpa"])
def test_logits_chunking_storage_and_request_isolation(backend):
    model = tiny()
    ids = torch.tensor([[1, 7, 11, 4, 5, 9, 10, 12], [8, 10, 3, 4, 14, 9, 3, 4]])
    reference = model(ids)
    caches = [KVCache(model, policy, 2, 8) for policy in ("dynamic", "static")]
    outputs = [[], []]
    for i, j in ((0, 2), (2, 3), (3, 6), (6, 8)):
        for output, cache in zip(outputs, caches):
            output.append(model(ids[:, i:j], backend=backend, cache=cache))
            assert cache.valid == j
        for layer in range(model.config.n_layers):
            for dynamic, fixed in zip(caches[0].prefix(layer), caches[1].prefix(layer)):
                torch.testing.assert_close(dynamic, fixed)
    for output, cache in zip(outputs, caches):
        torch.testing.assert_close(torch.cat(output, dim=1), reference, atol=1e-6, rtol=1e-5)
        with pytest.raises(ValueError, match="capacity"):
            model(ids[:, :1], cache=cache)
        assert cache.valid == 8
        cache.reset()
        assert cache.valid == 0
        torch.testing.assert_close(model(ids[:, :4], cache=cache), reference[:, :4])
    another = KVCache(model, "static", 2, 8)
    second_ids = ids.flip(dims=(1,))
    a = generate(model, ids[:, :3], 5, Sampling(), cache=KVCache(model, "dynamic", 2, 8))
    b = generate(model, second_ids[:, :3], 5, Sampling(), cache=another)
    assert a == generate(model, ids[:, :3], 5, Sampling())
    assert b == generate(model, second_ids[:, :3], 5, Sampling())


def test_invalid_cache_model_training_device_and_failed_append():
    model = tiny()
    prompt = torch.tensor([[1, 9]])
    cache = KVCache(model, "static", 1, 8)
    with pytest.raises(ValueError, match="gradients"):
        model(prompt, cache=cache)
    with torch.no_grad():
        with pytest.raises(ValueError, match="different model"):
            tiny()(prompt, cache=cache)
        assert cache.valid == 0 and not cache.invalid
        with pytest.raises(ValueError, match="batch"):
            model(prompt.repeat(2, 1), cache=cache)
        with pytest.raises(ValueError, match="unknown"):
            model(prompt, backend="invalid", cache=cache)
        with pytest.raises(RuntimeError, match="injected"):
            with cache.advance(model, prompt):
                raise RuntimeError("injected")
        assert cache.invalid and cache.valid == 0
        with pytest.raises(ValueError, match="invalid"):
            model(prompt, cache=cache)
    cache = KVCache(model, "dynamic", 1, 8)
    model.double()
    with torch.no_grad(), pytest.raises(ValueError, match="different model"):
        model(prompt, cache=cache)
    with pytest.raises(ValueError, match="byte budget"):
        KVCache(model, "static", 1, 8, max_bytes=1)


def test_reload_and_training_boundary_discard_old_cache():
    model = tiny()
    cache = KVCache(model, "dynamic", 1, 4)
    model.load_state_dict(model.state_dict())
    with pytest.raises(ValueError, match="revision"):
        cache.reset()
    cache = KVCache(model, "dynamic", 1, 4)
    model.train()
    model.eval()
    with pytest.raises(ValueError, match="revision"):
        cache.reset()
