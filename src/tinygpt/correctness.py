"""E01/E02 compare independent scalar oracles to the normal model entry points."""
from dataclasses import asdict
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from .attention import CausalAttention, attention_probabilities, attention_scores, causal_mask, manual_attention
from .config import ModelConfig
from .evidence import csv_write, json_write
from .model import Rotary, TinyGPT


def scalar_oracle(q, k, v, offset):
    batches, heads, rows, d = q.shape
    columns = k.size(-2)
    score_rows, probability_rows, output_rows = [], [], []
    for b in range(batches):
        for h in range(heads):
            for i in range(rows):
                scores = torch.stack([
                    sum(q[b, h, i, p] * k[b, h, j, p] for p in range(d)) / math.sqrt(d)
                    for j in range(columns)
                ])
                visible = scores[:offset + i + 1]
                weights = (visible - visible.max()).exp()
                weights = weights / weights.sum()
                probabilities = F.pad(weights, (0, columns - len(weights)))
                attended = sum(weights[j] * v[b, h, j] for j in range(len(weights)))
                score_rows.append(scores)
                probability_rows.append(probabilities)
                output_rows.append(attended)
    return (torch.stack(score_rows).reshape(batches, heads, rows, columns),
            torch.stack(probability_rows).reshape(batches, heads, rows, columns),
            torch.stack(output_rows).reshape_as(q))


def error_row(name, actual, expected, tolerance, **keys):
    delta = (actual.detach().double() - expected.detach().double()).abs()
    return dict(keys, metric=name, elements=delta.numel(), max_absolute=delta.max().item(),
                max_relative=(delta / expected.detach().abs().double().clamp_min(1e-5)).max().item(),
                **tolerance, within_tolerance=bool(torch.isclose(actual, expected, **tolerance).all().item()))


def run_e01(protocol, device, output):
    torch.manual_seed(protocol["correctness"]["seed"])
    rows = []
    for dtype in (torch.float64, torch.float32):
        tolerance = protocol["correctness"]["fp64" if dtype == torch.float64 else "fp32"]
        for batch, heads, queries, keys, dim in protocol["E01"]["shapes"]:
            q = torch.randn(batch, heads, dim, queries, dtype=dtype, device=device).transpose(-1, -2).requires_grad_()
            k = torch.randn(batch, heads, dim, keys, dtype=dtype, device=device).transpose(-1, -2).requires_grad_()
            v = torch.randn_like(k).requires_grad_()
            mask = causal_mask(queries, keys, keys - queries, device=device)
            reference = scalar_oracle(q, k, v, keys - queries)
            scores = attention_scores(q, k)
            probabilities = attention_probabilities(scores, mask)
            output_manual = manual_attention(q, k, v, mask)
            with sdpa_kernel(SDPBackend.MATH):
                output_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            target = torch.linspace(-0.7, 1.6, q.numel(), dtype=dtype, device=device).reshape_as(q)
            gradient = lambda trial: torch.autograd.grad((trial * target).sum(), (q, k, v), retain_graph=True)
            meta = {"dtype": str(dtype), "device": device, "case": f"{batch},{heads},{queries},{keys},{dim}"}
            for key, actual, expected in zip(("scores", "probabilities", "manual_output", "sdpa_math_output"),
                                              (scores, probabilities, output_manual, output_sdpa), (*reference, reference[-1])):
                rows.append(error_row(key, actual, expected, tolerance, **meta))
            expected_grads = gradient(reference[-1])
            for backend, trial in (("manual", output_manual), ("sdpa_math", output_sdpa)):
                for key, actual, expected in zip("qkv", gradient(trial), expected_grads):
                    rows.append(error_row(f"{backend}_grad_{key}", actual, expected, tolerance, **meta))

        qkv_model = CausalAttention(8, 2).to(device=device, dtype=dtype)
        alt = CausalAttention(8, 2).to(device=device, dtype=dtype)
        alt.load_state_dict(qkv_model.state_dict())
        x = torch.randn(2, 4, 8, device=device, dtype=dtype, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        mask = causal_mask(4, 4, device=device)
        actual = qkv_model(x, mask)
        projected = []
        for layer in (alt.q, alt.k, alt.v):
            projected.append(torch.stack([y @ layer.weight[h*4:(h+1)*4].T for h in range(2)], dim=1))
        expected = torch.cat(scalar_oracle(*projected, 0)[-1].unbind(dim=1), dim=-1) @ alt.o.weight.T
        label = torch.randn_like(expected)
        grads = torch.autograd.grad((actual * label).sum(), (x, *qkv_model.parameters()))
        alt_grads = torch.autograd.grad((expected * label).sum(), (y, *alt.parameters()))
        base = {"dtype": str(dtype), "device": device, "case": "MHA_projection_2x4x8"}
        rows.append(error_row("mha_output", actual, expected, tolerance, **base))
        for key, a, b in zip(("input", "q_weight", "k_weight", "v_weight", "o_weight"), grads, alt_grads):
            rows.append(error_row(f"mha_grad_{key}", a, b, tolerance, **base))
    csv_write(output / "errors.csv", rows)
    if not all(row["within_tolerance"] for row in rows):
        raise AssertionError("E01 tolerance exceeded; see errors.csv")
    return {"measurements": len(rows), "max_absolute": max(row["max_absolute"] for row in rows)}


def run_e02(protocol, device, output):
    torch.manual_seed(protocol["E02"]["seed"])
    config = ModelConfig(41, 24, 3, 2, 16)
    model = TinyGPT(config).to(device=device, dtype=torch.float64).eval()
    t = protocol["correctness"]["fp64"]
    ids = torch.randint(config.vocab_size, (2, 12), device=device)
    logits = model(ids)
    rows = []
    for prefix in protocol["E02"]["prefixes"]:
        changed = ids.clone()
        changed[:, prefix:] = (changed[:, prefix:] + 7) % config.vocab_size
        rows.append(error_row("prefix_logits", model(changed)[:, :prefix], logits[:, :prefix],
                              t, prefix=prefix))
    x = torch.randn(2, 3, 1, config.head_dim, device=device, dtype=torch.float64)
    y = torch.randn_like(x)
    rope = model.rotary
    rows.append(error_row("origin", rope.rotate(x, 0), x, t))
    rows.append(error_row("norm", rope.rotate(x, 5).norm(dim=-1), x.norm(dim=-1), t))
    rows.append(error_row("relative_dot", (rope.rotate(x, 5) * rope.rotate(y, 8)).sum(-1),
                          (x * rope.rotate(y, 3)).sum(-1), t))
    pair = Rotary(2, 9, 10000).to(device)
    unit = torch.tensor([1., 0.], device=device, dtype=x.dtype).reshape(1, 1, 1, 2)
    point = torch.tensor([math.cos(3), math.sin(3)], device=device, dtype=x.dtype).reshape_as(unit)
    rows.append(error_row("scalar_rotation", pair.rotate(unit, 3), point, t))
    variables = torch.randn(1, 6, 8, dtype=torch.float64, device=device, requires_grad=True)
    attention = CausalAttention(8, 2).to(device=device, dtype=torch.float64)
    gradient = torch.autograd.grad(attention(variables, causal_mask(6, 6, device=device))[:, :3].square().sum(),
                                   variables)[0]
    rows.append(error_row("future_gradient", gradient[:, 3:], torch.zeros_like(gradient[:, 3:]), t))
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    actual_params = sum(p.numel() for p in model.parameters())
    clone = TinyGPT(config).to(device=device, dtype=torch.float64)
    clone.load_state_dict(model.state_dict())
    gradient_ok = all(p.grad is not None and p.grad.isfinite().all().item() for p in model.parameters())
    result = {"configuration": asdict(config), "parameters": actual_params, "theoretical": config.parameter_count,
              "forward_shape": list(logits.shape), "loss": loss.item(), "gradient_finite": gradient_ok,
              "tied": model.embedding.weight is model.lm_head.weight,
              "tied_after_reload": clone.embedding.weight is clone.lm_head.weight}
    csv_write(output / "errors.csv", rows)
    json_write(output / "model.json", result)
    if not (all(row["within_tolerance"] for row in rows) and gradient_ok and result["tied"]
            and result["tied_after_reload"] and actual_params == config.parameter_count):
        raise AssertionError("E02 invariant failed")
    return result
