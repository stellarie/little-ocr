"""Deterministic tests for little-ocr v2 distilled+EMA QAT hill-climbing."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from little_ocr.v2.hillclimb import DistillConfig, ModelEMA, train_distilled_qat
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.train import TrainConfig, train_steps


def _make_synthetic_batch(n_classes: int = 8, per_class: int = 4, seed: int = 123):
    """Create a deterministic, separable 8-class synthetic image batch."""
    g = torch.Generator().manual_seed(seed)
    xs = []
    ys = []
    for c in range(n_classes):
        # Distinct class template + small deterministic noise
        template = torch.randn(1, 32, 32, generator=g) * 0.8
        for _ in range(per_class):
            noise = torch.randn(1, 32, 32, generator=g) * 0.1
            xs.append(template + noise)
            ys.append(c)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def test_model_ema_updates_and_applies():
    """ModelEMA tracks exponential moving average of shadow weights and applies them cleanly."""
    model = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)

    ema = ModelEMA(model, decay=0.9)
    assert ema.num_updates == 0
    assert torch.allclose(ema.shadow["weight"], torch.ones_like(model.weight))

    with torch.no_grad():
        model.weight.fill_(2.0)
    ema.update()
    assert ema.num_updates == 1
    # 0.9 * 1.0 + 0.1 * 2.0 = 1.1
    assert torch.allclose(ema.shadow["weight"], torch.full_like(model.weight, 1.1))

    target = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        target.weight.zero_()
    ema.apply_to(target)
    assert torch.allclose(target.weight, torch.full_like(target.weight, 1.1))


def test_train_distilled_qat_reduces_loss_and_aligns_with_teacher():
    """Distilled+EMA QAT reduces loss, emits finite telemetry, and stays aligned with fp32 teacher."""
    x_train, y_train = _make_synthetic_batch(n_classes=8, per_class=4, seed=7)

    torch.manual_seed(42)
    teacher_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    train_steps(
        teacher_fp32,
        x_train,
        y_train,
        cfg=TrainConfig(lr=3e-3, batch_size=32, total_steps=20, seed=42),
    )

    torch.manual_seed(42)
    student_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    res = train_distilled_qat(
        teacher_fp32,
        student_t2,
        x_train,
        y_train,
        train_cfg=TrainConfig(
            lr=1e-3,
            batch_size=32,
            total_steps=15,
            margin_start=0.15,
            margin_end=0.15,
            seed=42,
        ),
        distill_cfg=DistillConfig(ema_decay=0.9),
    )

    assert res["last_step_loss"] < res["initial_loss"]
    assert res["ema_updates"] == 15
    assert res["teacher_student_cos"] > 0.7

    telem = res["telemetry"]
    assert math.isfinite(telem["emb_std"]) and telem["emb_std"] > 0.0
    assert math.isfinite(telem["grad_norm"])
    assert math.isfinite(telem["t2_zero_rate"]) and 0.0 <= telem["t2_zero_rate"] <= 1.0
