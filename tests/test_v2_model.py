"""Deterministic unit tests for little-ocr v2 model and quantization."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from little_ocr.v2 import (
    CosFaceHead,
    RecogniserV2,
    V2Config,
    dequantize_prototypes_q8,
    q8_prototype_logits,
    quantize_prototypes_q8,
)


@pytest.mark.parametrize("preset", ["nano", "nano_wide", "base"])
@pytest.mark.parametrize("ternary", [False, True])
def test_forward_backward_shapes(preset: str, ternary: bool):
    torch.manual_seed(42)
    cfg = getattr(V2Config, preset)(n_prototypes=128, ternary=ternary)
    model = RecogniserV2(cfg)
    x = torch.randn(4, 32, 32)
    targets = torch.tensor([0, 17, 63, 127], dtype=torch.long)

    logits, emb = model(x, targets=targets, margin=0.25)
    assert logits.shape == (4, 128)
    assert emb.shape == (4, 128)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(4), atol=1e-5)

    loss = F.cross_entropy(logits, targets)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"


@pytest.mark.parametrize("preset", ["nano", "nano_wide", "base"])
@pytest.mark.parametrize("ternary", [False, True])
def test_final_cls_only_equivalence(preset: str, ternary: bool):
    torch.manual_seed(7)
    cfg_opt = getattr(V2Config, preset)(
        n_prototypes=64, ternary=ternary, final_cls_only=True
    )
    cfg_full = getattr(V2Config, preset)(
        n_prototypes=64, ternary=ternary, final_cls_only=False
    )
    m_opt = RecogniserV2(cfg_opt)
    m_full = RecogniserV2(cfg_full)
    m_full.load_state_dict(m_opt.state_dict())
    m_opt.eval()
    m_full.eval()

    x = torch.randn(3, 32, 32)
    with torch.no_grad():
        logits_opt, emb_opt = m_opt(x)
        logits_full, emb_full = m_full(x)

    assert (emb_opt - emb_full).abs().max().item() < 1e-5
    assert (logits_opt - logits_full).abs().max().item() < 1e-5


def test_q8_prototype_roundtrip_and_packing():
    torch.manual_seed(123)
    n, d = 512, 128
    w = F.normalize(torch.randn(n, d), dim=-1)

    q_weight, scales = quantize_prototypes_q8(w)
    assert q_weight.dtype == torch.int8
    assert q_weight.shape == (n, d)
    assert scales.dtype == torch.float16
    assert scales.shape == (n, d // 32)

    # Exact packing math: 128 int8 bytes + 4 fp16 bytes (8 B) = 136 bytes/prototype
    bytes_per_proto = (q_weight.numel() * q_weight.element_size() + scales.numel() * scales.element_size()) // n
    assert bytes_per_proto == 136

    w_rec = dequantize_prototypes_q8(q_weight, scales)
    cos_sim = F.cosine_similarity(w, w_rec, dim=-1)
    assert cos_sim.min().item() > 0.999

    emb = F.normalize(torch.randn(8, d), dim=-1)
    logits_fp32 = F.linear(emb, w) * 24.0
    logits_q8 = q8_prototype_logits(emb, q_weight, scales, scale=24.0)
    assert logits_q8.shape == (8, n)
    assert (logits_fp32 - logits_q8).abs().max().item() < 0.15


def test_cosface_margin_behavior():
    torch.manual_seed(99)
    scale = 24.0
    margin = 0.35
    head = CosFaceHead(embed_dim=128, n_prototypes=32, scale=scale)
    emb = F.normalize(torch.randn(5, 128), dim=-1)
    targets = torch.tensor([1, 5, 10, 20, 31], dtype=torch.long)

    logits_no_m = head(emb, targets=None, margin=0.0)
    logits_m = head(emb, targets=targets, margin=margin)
    diff = logits_no_m - logits_m

    for i, t in enumerate(targets.tolist()):
        assert torch.isclose(diff[i, t], torch.tensor(scale * margin), atol=1e-4)
        mask = torch.ones(32, dtype=torch.bool)
        mask[t] = False
        assert torch.allclose(diff[i, mask], torch.zeros(31), atol=1e-6)


def test_estimate_bytes_nano_under_2mb():
    cfg = V2Config.nano(n_prototypes=10000, ternary=True)
    model = RecogniserV2(cfg)
    est = model.estimate_bytes()

    assert est["q8_prototype_bytes"] == 10000 * 136
    assert est["t2_backbone_bytes"] > 0
    assert est["fp32_backbone_bytes"] > 0
    assert est["total_quantized_bytes"] == (
        est["t2_backbone_bytes"] + est["fp32_backbone_bytes"] + est["q8_prototype_bytes"]
    )
    assert est["total_quantized_bytes"] < 2_000_000


def test_estimate_bytes_nano_wide():
    cfg = V2Config.nano_wide(n_prototypes=10000, ternary=True)
    model = RecogniserV2(cfg)
    est = model.estimate_bytes()

    assert cfg.hidden == 192
    assert cfg.n_heads == 6
    assert cfg.ffn == 384
    assert isinstance(model.embed_proj, nn.Linear)
    assert est["t2_backbone_bytes"] < 600_000
    assert est["q8_prototype_bytes"] == 10000 * 136
    assert est["total_quantized_bytes"] == (
        est["t2_backbone_bytes"] + est["fp32_backbone_bytes"] + est["q8_prototype_bytes"]
    )
    assert est["total_quantized_bytes"] < 2_500_000
