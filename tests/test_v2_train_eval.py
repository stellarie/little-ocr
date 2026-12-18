"""Deterministic tests for little-ocr v2 training and promotion-gated eval."""
from __future__ import annotations

import math

import pytest
import torch

from little_ocr.v2.eval import PromotionGates, check_promotion, evaluate_arms
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.train import (
    TrainConfig,
    compute_telemetry,
    cosface_margin,
    cosine_lr,
    train_steps,
)


def _synthetic_glyphs(n_classes: int = 8, per_class: int = 2, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    xs = []
    ys = []
    for c in range(n_classes):
        proto = torch.zeros(1, 32, 32)
        row = (c % 4) * 8
        col = (c // 4) * 16
        proto[:, row : row + 8, col : col + 16] = 1.0
        for _ in range(per_class):
            noise = torch.randn(1, 32, 32, generator=gen) * 0.05
            xs.append((proto + noise).clamp(0.0, 1.0))
            ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def test_cosine_lr_warmup_peak_and_floor():
    peak = 1e-3
    total = 100
    lr_start = cosine_lr(0, total, peak, warmup_frac=0.05, min_lr_frac=0.10)
    lr_peak = cosine_lr(4, total, peak, warmup_frac=0.05, min_lr_frac=0.10)
    lr_post_warmup = cosine_lr(5, total, peak, warmup_frac=0.05, min_lr_frac=0.10)
    lr_mid = cosine_lr(52, total, peak, warmup_frac=0.05, min_lr_frac=0.10)
    lr_end = cosine_lr(99, total, peak, warmup_frac=0.05, min_lr_frac=0.10)

    assert 0.0 < lr_start < peak
    assert math.isclose(lr_peak, peak, rel_tol=1e-6)
    assert math.isclose(lr_post_warmup, peak, rel_tol=1e-6)
    assert lr_end < lr_mid < lr_post_warmup
    assert math.isclose(lr_end, peak * 0.10, rel_tol=1e-6)


def test_cosface_margin_ramp():
    assert cosface_margin(0, 100, 0.0, 0.15, 0.4) == pytest.approx(0.0)
    assert cosface_margin(20, 100, 0.0, 0.15, 0.4) == pytest.approx(0.075)
    assert cosface_margin(40, 100, 0.0, 0.15, 0.4) == pytest.approx(0.15)
    assert cosface_margin(99, 100, 0.0, 0.15, 0.4) == pytest.approx(0.15)


def test_memorise_smoke_and_telemetry():
    torch.manual_seed(42)
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=7)
    model = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    cfg = TrainConfig(total_steps=60, batch_size=16, lr=3e-3, seed=42)

    result = train_steps(model, x, y, cfg)
    assert result["final_loss"] < result["initial_loss"] * 0.25
    assert result["final_acc"] >= 0.875

    tel = result["telemetry"]
    assert math.isfinite(tel["emb_std"]) and tel["emb_std"] > 0.0
    assert math.isfinite(tel["grad_norm"]) and tel["grad_norm"] >= 0.0
    assert tel["t2_zero_rate"] == 0.0

    model_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    _, emb = model_t2(x[:4])
    tel_t2 = compute_telemetry(model_t2, emb, grad_norm=0.5)
    assert 0.0 < tel_t2["t2_zero_rate"] < 1.0


def test_evaluate_arms_runs_abc_cleanly():
    torch.manual_seed(123)
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=11)
    model_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    model_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    model_t2.load_state_dict(model_fp32.state_dict())

    metrics = evaluate_arms(model_fp32, model_t2, x, y)
    for key in ("fp32_acc", "t2_acc", "q8_acc", "t2_drop", "q8_drop"):
        assert key in metrics
        assert math.isfinite(metrics[key])
    assert metrics["t2_drop"] == pytest.approx(metrics["fp32_acc"] - metrics["t2_acc"])
    assert metrics["q8_drop"] == pytest.approx(metrics["t2_acc"] - metrics["q8_acc"])


def test_check_promotion_rejects_near_random_and_accepts_healthy():
    gates = PromotionGates()

    # Near-random v1-style stage-1 pair MUST be rejected even though t2_drop < 0.02
    ok_bad, reasons_bad = check_promotion(
        "50class",
        {"fp32_acc": 0.04, "t2_acc": 0.0217},
        gates,
    )
    assert not ok_bad
    assert any("floor" in r for r in reasons_bad)

    # Healthy stage-1 pair MUST be accepted
    ok_good, reasons_good = check_promotion(
        "50class",
        {"fp32_acc": 0.50, "t2_acc": 0.49, "q8_acc": 0.488},
        gates,
    )
    assert ok_good
    assert reasons_good == []

    # Excessive q8 drop MUST be rejected
    ok_q8, reasons_q8 = check_promotion(
        "50class",
        {"fp32_acc": 0.50, "t2_acc": 0.49, "q8_acc": 0.480},
        gates,
    )
    assert not ok_q8
    assert any("q8_drop" in r for r in reasons_q8)


def test_jepa_disabled_preserves_exact_baseline():
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=13)
    torch.manual_seed(42)
    model_a = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    torch.manual_seed(42)
    model_b = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))

    res_a = train_steps(
        model_a,
        x,
        y,
        TrainConfig(total_steps=12, batch_size=8, lr=3e-3, seed=42),
    )
    res_b = train_steps(
        model_b,
        x,
        y,
        TrainConfig(total_steps=12, batch_size=8, lr=3e-3, seed=42, jepa_lambda=0.0),
    )
    assert res_a["final_loss"] == res_b["final_loss"]
    assert all(row["jepa_loss"] == 0.0 for row in res_b["history"])

    with torch.no_grad():
        assert torch.allclose(model_b.encode(x[:4]), model_b.encode_masked(x[:4], 0.0))


def test_jepa_auxiliary_loss_deterministic_and_non_collapsed():
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=17)
    cfg = TrainConfig(
        total_steps=30,
        batch_size=16,
        lr=3e-3,
        seed=42,
        jepa_lambda=0.5,
        jepa_mask_ratio=0.25,
        jepa_cross_view=True,
    )

    torch.manual_seed(99)
    model_1 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    res_1 = train_steps(model_1, x, y, cfg)

    torch.manual_seed(99)
    model_2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    res_2 = train_steps(model_2, x, y, cfg)

    assert res_1["final_loss"] == res_2["final_loss"]
    assert res_1["final_loss"] < res_1["initial_loss"]
    assert all(math.isfinite(row["jepa_loss"]) for row in res_1["history"])
    assert res_1["telemetry"]["emb_std"] > 0.0


def test_jepa_auxiliary_loss_with_ternary():
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=19)
    torch.manual_seed(77)
    model = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    cfg = TrainConfig(
        total_steps=20,
        batch_size=16,
        lr=3e-3,
        seed=42,
        jepa_lambda=0.5,
        jepa_mask_ratio=0.25,
        jepa_cross_view=True,
    )
    res = train_steps(model, x, y, cfg)
    assert res["final_loss"] < res["initial_loss"]
    assert all(math.isfinite(row["jepa_loss"]) for row in res["history"])
    assert res["telemetry"]["emb_std"] > 0.0
    assert 0.0 < res["telemetry"]["t2_zero_rate"] < 1.0


def test_sparse_jepa_with_predictor_no_mask():
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=23)
    torch.manual_seed(42)
    model = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    cfg = TrainConfig(
        total_steps=60,
        batch_size=16,
        lr=3e-3,
        seed=42,
        jepa_lambda=0.5,
        jepa_mask_ratio=0.0,
        jepa_cross_view=True,
        jepa_every=4,
        jepa_batch_frac=0.5,
        jepa_predictor=True,
    )
    res = train_steps(model, x, y, cfg)
    assert res["final_loss"] < res["initial_loss"]
    assert all(math.isfinite(row["jepa_loss"]) for row in res["history"])
    assert res["history"][0]["jepa_loss"] > 0.0
    assert res["history"][1]["jepa_loss"] == 0.0
    assert res["telemetry"]["emb_std"] >= 0.05


def test_freeze_backbone_updates_only_head():
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=29)
    torch.manual_seed(55)
    model = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    head_before = model.head.weight.detach().clone()
    backbone_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("head.")
    }

    cfg = TrainConfig(
        total_steps=10,
        batch_size=16,
        lr=3e-3,
        seed=42,
        freeze_backbone=True,
    )
    train_steps(model, x, y, cfg)

    assert not torch.equal(model.head.weight.detach(), head_before)
    for name, param in model.named_parameters():
        if not name.startswith("head."):
            assert torch.equal(param.detach(), backbone_before[name]), (
                f"backbone param {name} changed under freeze_backbone=True"
            )
            assert param.requires_grad


def test_evaluate_arms_returns_finite_losses():
    torch.manual_seed(123)
    x, y = _synthetic_glyphs(n_classes=8, per_class=2, seed=31)
    model_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    model_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    model_t2.load_state_dict(model_fp32.state_dict())

    metrics = evaluate_arms(model_fp32, model_t2, x, y)
    for key in ("fp32_loss", "t2_loss", "q8_loss"):
        assert key in metrics
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
