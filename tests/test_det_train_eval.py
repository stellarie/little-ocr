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
from little_ocr.det.train import DetTrainConfig, compare_q8_vs_t2, train_detector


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
        log_every=1,
        eval_every=1,
        bench_iters=0,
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

    metrics_path = out_dir / "metrics.jsonl"
    assert metrics_path.is_file()
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    events = {r["event"] for r in records}
    assert {"train_step", "val_eval", "export_verify"} <= events

    train_records = [r for r in records if r["event"] == "train_step"]
    assert len(train_records) == 4
    expected_train_keys = {
        "event",
        "phase",
        "step",
        "total_steps",
        "lr",
        "loss",
        "loss_mask",
        "loss_kernel",
        "loss_orient",
        "grad_norm",
        "step_ms",
        "samples_per_sec",
        "elapsed_s",
        "eta_s",
    }
    for rec in train_records:
        assert expected_train_keys <= set(rec.keys())

    val_records = [r for r in records if r["event"] == "val_eval"]
    assert len(val_records) >= 2
    for rec in val_records:
        assert {"event", "phase", "step", "metrics"} <= set(rec.keys())

    export_records = [r for r in records if r["event"] == "export_verify"]
    assert len(export_records) == 1
    exp = export_records[0]
    assert exp["quant_mode"] == quant_mode
    assert exp["ldet_bytes"] > 0
    assert exp["parity_max_abs_diff"] >= 0.0
    assert "unpacked_weights_bytes" in exp["memory_bytes"]
    assert exp["benchmark"] == {}


def test_compare_q8_vs_t2_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "shootout"
    cfg = DetTrainConfig(
        out_stride=2,
        fp32_steps=2,
        qat_steps=2,
        batch_size=2,
        width=128,
        height=64,
        seed=11,
        val_samples=4,
        out_dir=str(out_dir),
        log_every=1,
        eval_every=2,
        bench_iters=0,
    )

    result = compare_q8_vs_t2(cfg)

    shootout_path = out_dir / "shootout_summary.json"
    assert shootout_path.is_file()
    shootout = json.loads(shootout_path.read_text(encoding="utf-8"))

    assert (out_dir / "q8" / "det_q8.ldet").is_file()
    assert (out_dir / "t2" / "det_t2.ldet").is_file()
    assert shootout["winner"] in ("q8", "t2")
    assert "FP32" in shootout["table"]
    assert "q8" in shootout["table"]
    assert "t2" in shootout["table"]

    for variant in ("q8", "t2"):
        v = shootout[variant]
        assert set(v["deltas_vs_fp32"].keys()) == {
            "delta_mask_dice",
            "delta_kernel_dice",
            "delta_orient_mae_deg",
        }
        assert v["verify"]["ldet_bytes"] > 0
        assert v["verify"]["parity_max_abs_diff"] >= 0.0
        assert "unpacked_weights_bytes" in v["verify"]["memory_bytes"]

    assert result["shootout"]["winner"] == shootout["winner"]
