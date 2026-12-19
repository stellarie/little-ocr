"""Tests for little-det loss, evaluation, and training/QAT/export pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from little_ocr.det.config import DetConfig
from little_ocr.det.eval import evaluate_detector
from little_ocr.det.export import load_ldet
from little_ocr.det.loss import DetLoss
from little_ocr.det.model import LittleDet
from little_ocr.det.synth import SynthConfig, SynthDetDataset
from little_ocr.det.train import DetTrainConfig, train_detector


def test_det_loss_finite_and_backward() -> None:
    torch.manual_seed(0)
    pred = torch.randn(2, 4, 16, 24, requires_grad=True)
    text_mask = (torch.rand(2, 16, 24) > 0.7).float()
    line_kernel = (torch.rand(2, 16, 24) > 0.85).float()
    angles = torch.rand(2, 16, 24) * 3.14159265
    cos_2theta = torch.cos(2.0 * angles)
    sin_2theta = torch.sin(2.0 * angles)
    orient_mask = (torch.rand(2, 16, 24) > 0.8).float()

    criterion = DetLoss()
    total_loss, metrics = criterion(
        pred, text_mask, line_kernel, cos_2theta, sin_2theta, orient_mask
    )

    assert torch.isfinite(total_loss)
    assert set(metrics.keys()) == {"loss_mask", "loss_kernel", "loss_orient"}
    for val in metrics.values():
        assert isinstance(val, float)
        assert val >= 0.0

    total_loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum().item()) > 0.0


def test_det_loss_empty_orient_mask() -> None:
    torch.manual_seed(1)
    pred = torch.randn(2, 4, 12, 16, requires_grad=True)
    zeros = torch.zeros(2, 12, 16)

    criterion = DetLoss()
    total_loss, metrics = criterion(pred, zeros, zeros, zeros, zeros, zeros)

    assert torch.isfinite(total_loss)
    assert metrics["loss_orient"] == 0.0
    total_loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_evaluate_detector_keys_and_ranges() -> None:
    torch.manual_seed(2)
    cfg = DetConfig.nano(quant_mode="fp32", out_stride=2)
    model = LittleDet(cfg)

    synth_cfg = SynthConfig(width=128, height=64, out_stride=2, p_hard_neg_only=0.25)
    ds = SynthDetDataset(length=6, cfg=synth_cfg, base_seed=123)
    samples = [ds[i] for i in range(6)]

    metrics = evaluate_detector(model, samples, device="cpu")
    expected_keys = {
        "text_mask_dice",
        "line_kernel_dice",
        "orient_mae_deg",
        "hard_neg_fp_rate",
        "line_count_mae",
    }
    assert set(metrics.keys()) == expected_keys
    assert 0.0 <= metrics["text_mask_dice"] <= 1.0
    assert 0.0 <= metrics["line_kernel_dice"] <= 1.0
    assert 0.0 <= metrics["orient_mae_deg"] <= 90.0
    assert 0.0 <= metrics["hard_neg_fp_rate"] <= 1.0
    assert metrics["line_count_mae"] >= 0.0


@pytest.mark.parametrize("quant_mode", ["q8", "t2"])
def test_train_detector_smoke_q8_and_t2(tmp_path: Path, quant_mode: str) -> None:
    out_dir = tmp_path / f"run_{quant_mode}"
    cfg = DetTrainConfig(
        quant_mode=quant_mode,
        out_stride=2,
        fp32_steps=2,
        qat_steps=2,
        batch_size=2,
        width=128,
        height=64,
        seed=7,
        val_samples=4,
        out_dir=str(out_dir),
    )

    summary = train_detector(cfg)

    assert (out_dir / "fp32.pt").is_file()
    assert (out_dir / f"{quant_mode}.pt").is_file()
    ldet_path = Path(summary["export"]["path"])
    assert ldet_path.is_file()
    assert summary["export"]["file_bytes"] > 0

    header, tensors = load_ldet(ldet_path)
    assert header["config"]["quant_mode"] == quant_mode
    assert len(tensors) == summary["export"]["n_tensors"]

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["config"]["quant_mode"] == quant_mode
    assert loaded["fp32_metrics"] is not None
    assert loaded["quant_metrics"] is not None
