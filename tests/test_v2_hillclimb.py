"""Deterministic tests for little-ocr v2 distilled+EMA QAT hill-climbing."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from little_ocr.v2.hillclimb import DistillConfig, ModelEMA, train_distilled_qat
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.train import TrainConfig, build_oversample_pool, train_steps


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


def test_train_distilled_qat_upgraded_options_and_logging(capsys):
    """Supports kl_temp/ema_decay, backbone_lr, margin_delay_frac, sample_pool, hard_pairs, and logging."""
    x_train, y_train = _make_synthetic_batch(n_classes=8, per_class=4, seed=19)

    torch.manual_seed(42)
    teacher_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    train_steps(
        teacher_fp32,
        x_train,
        y_train,
        cfg=TrainConfig(lr=3e-3, batch_size=32, total_steps=20, seed=42),
    )

    pool = build_oversample_pool(y_train, hard_class_ids={0, 1}, oversample_factor=2)
    assert pool is not None

    torch.manual_seed(42)
    student_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    res = train_distilled_qat(
        teacher_fp32,
        student_t2,
        x_train,
        y_train,
        train_cfg=TrainConfig(
            lr=2e-3,
            backbone_lr=5e-4,
            batch_size=16,
            total_steps=12,
            margin_start=0.0,
            margin_end=0.15,
            margin_ramp_frac=0.5,
            margin_delay_frac=0.25,
            seed=42,
            log_every=6,
            log_prefix="test-qat",
            num_threads=1,
        ),
        distill_cfg=DistillConfig(kl_temp=3.0, kl_weight=0.5, ema_decay=0.999),
        sample_pool=pool,
        hard_pairs=[(0, 1), (2, 3)],
        hard_pair_weight=0.2,
        hard_pair_margin=2.0,
    )

    captured = capsys.readouterr().out
    assert "[test-qat] step 6/12" in captured
    assert "[test-qat] step 12/12" in captured
    for token in ("loss ", "ce ", "kl ", "cos ", "lr ", "z ", "smp/s", "elap ", "eta "):
        assert token in captured

    # margin_delay_frac=0.25 holds margin at margin_start for the first 3 steps.
    assert res["history"][0]["margin"] == pytest.approx(0.0)
    assert res["history"][2]["margin"] == pytest.approx(0.0)
    assert res["history"][-1]["margin"] > 0.0
    assert res["ema_updates"] == 12
    assert math.isfinite(res["final_loss"])
    assert 0.0 <= res["final_acc"] <= 1.0


def test_train_distilled_qat_freeze_backbone_and_eval_max_samples():
    """Supports freeze_backbone restoration and eval_train_max_samples (0 and positive subset)."""
    x_train, y_train = _make_synthetic_batch(n_classes=8, per_class=4, seed=29)

    torch.manual_seed(42)
    teacher_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    train_steps(
        teacher_fp32,
        x_train,
        y_train,
        cfg=TrainConfig(lr=3e-3, batch_size=32, total_steps=15, seed=42),
    )

    teacher_head = teacher_fp32.head.weight.detach().clone()
    teacher_backbone = {
        name: param.detach().clone()
        for name, param in teacher_fp32.named_parameters()
        if not name.startswith("head.")
    }

    student_skip = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    res_skip = train_distilled_qat(
        teacher_fp32,
        student_skip,
        x_train,
        y_train,
        train_cfg=TrainConfig(
            lr=3e-3,
            batch_size=16,
            total_steps=6,
            seed=42,
            freeze_backbone=True,
        ),
        distill_cfg=DistillConfig(kl_temp=3.0, kl_weight=0.5, ema_decay=0.9),
        eval_train_max_samples=0,
    )
    assert res_skip["final_acc"] == 0.0
    assert res_skip["teacher_student_cos"] == 0.0
    assert res_skip["final_loss"] == pytest.approx(res_skip["last_step_loss"])
    assert not torch.allclose(student_skip.head.weight.detach(), teacher_head, atol=1e-6)
    for name, param in student_skip.named_parameters():
        assert param.requires_grad
        if not name.startswith("head."):
            assert torch.allclose(param.detach(), teacher_backbone[name], atol=1e-6)

    student_sub = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))
    res_sub = train_distilled_qat(
        teacher_fp32,
        student_sub,
        x_train,
        y_train,
        train_cfg=TrainConfig(lr=1e-3, batch_size=16, total_steps=6, seed=42),
        distill_cfg=DistillConfig(kl_temp=3.0, kl_weight=0.5, ema_decay=0.999),
        eval_train_max_samples=8,
    )
    assert 0.0 <= res_sub["final_acc"] <= 1.0
    assert math.isfinite(res_sub["final_loss"]) and res_sub["final_loss"] > 0.0
    assert -1.0 <= res_sub["teacher_student_cos"] <= 1.0


def test_train_distilled_qat_freeze_t2_frac():
    """freeze_t2_frac=0.2 freezes quant_linears weights for the final 20% of steps and restores requires_grad."""
    x_train, y_train = _make_synthetic_batch(n_classes=8, per_class=4, seed=37)

    torch.manual_seed(42)
    teacher_fp32 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=False))
    train_steps(
        teacher_fp32,
        x_train,
        y_train,
        cfg=TrainConfig(lr=3e-3, batch_size=32, total_steps=15, seed=42),
    )

    total_steps = 10
    freeze_frac = 0.2
    freeze_step = int((1.0 - freeze_frac) * total_steps)  # step 8

    torch.manual_seed(42)
    student_t2 = RecogniserV2(V2Config.nano(n_prototypes=8, ternary=True))

    step_counter = {"n": 0}
    frozen_snapshots: dict[str, torch.Tensor] = {}
    head_at_freeze: list[torch.Tensor] = []
    frozen_checks = {"count": 0}

    def _pre_hook(module: nn.Module, _inputs) -> None:
        if not module.training:
            return
        step = step_counter["n"]
        step_counter["n"] += 1
        if step == freeze_step:
            for name, mod in student_t2.quant_linears():
                assert mod.weight.requires_grad is False
                frozen_snapshots[name] = mod.weight.detach().clone()
            head_at_freeze.append(student_t2.head.weight.detach().clone())
        elif step > freeze_step:
            frozen_checks["count"] += 1
            for name, mod in student_t2.quant_linears():
                assert mod.weight.requires_grad is False
                assert torch.equal(mod.weight.detach(), frozen_snapshots[name])

    handle = student_t2.register_forward_pre_hook(_pre_hook)
    try:
        res = train_distilled_qat(
            teacher_fp32,
            student_t2,
            x_train,
            y_train,
            train_cfg=TrainConfig(
                lr=2e-3,
                batch_size=32,
                total_steps=total_steps,
                seed=42,
            ),
            distill_cfg=DistillConfig(ema_decay=0.9, freeze_t2_frac=freeze_frac),
        )
    finally:
        handle.remove()

    assert len(frozen_snapshots) > 0
    assert frozen_checks["count"] == total_steps - freeze_step - 1
    # Non-quantized head weights continued updating during the frozen phase.
    assert not torch.allclose(student_t2.head.weight.detach(), head_at_freeze[0], atol=1e-6)
    # requires_grad restored for every parameter in finally:.
    for param in student_t2.parameters():
        assert param.requires_grad is True
    assert res["ema_updates"] == total_steps
    assert math.isfinite(res["final_loss"])
