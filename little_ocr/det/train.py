"""Training, QAT, and quantization comparison pipeline for little-det."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import DetConfig
from .eval import evaluate_detector
from .export import export_ldet
from .loss import DetLoss
from .model import LittleDet
from .synth import SynthConfig, SynthDetDataset
from .targets import DetSample


@dataclass
class DetTrainConfig:
    """Training and QAT hyperparameters for LittleDet."""

    quant_mode: str = "q8"
    out_stride: int = 2
    fp32_steps: int = 200
    qat_steps: int = 100
    batch_size: int = 8
    lr: float = 3e-3
    qat_lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 320
    height: int = 180
    seed: int = 42
    val_samples: int = 32
    out_dir: str = "runs/det_nano"


def _collate_samples(
    samples: list[DetSample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images = np.stack([s.image for s in samples], axis=0)
    text_masks = np.stack([s.text_mask for s in samples], axis=0)
    line_kernels = np.stack([s.line_kernel for s in samples], axis=0)
    cos_2t = np.stack([s.cos_2theta for s in samples], axis=0)
    sin_2t = np.stack([s.sin_2theta for s in samples], axis=0)
    orient_masks = np.stack([s.orient_mask for s in samples], axis=0)

    x = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )
    return (
        x,
        torch.from_numpy(text_masks).to(device=device, dtype=torch.float32),
        torch.from_numpy(line_kernels).to(device=device, dtype=torch.float32),
        torch.from_numpy(cos_2t).to(device=device, dtype=torch.float32),
        torch.from_numpy(sin_2t).to(device=device, dtype=torch.float32),
        torch.from_numpy(orient_masks).to(device=device, dtype=torch.float32),
    )


def _run_train_steps(
    model: LittleDet,
    dataset: SynthDetDataset,
    criterion: DetLoss,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    start_idx: int = 0,
) -> dict[str, float]:
    """Run a fixed number of AdamW + CosineAnnealingLR steps."""
    if steps <= 0:
        return {"loss": 0.0, "loss_mask": 0.0, "loss_kernel": 0.0, "loss_orient": 0.0}

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))

    n_ds = len(dataset)
    last_metrics = {"loss": 0.0, "loss_mask": 0.0, "loss_kernel": 0.0, "loss_orient": 0.0}
    cursor = start_idx

    for _ in range(steps):
        batch = [dataset[(cursor + i) % n_ds] for i in range(batch_size)]
        cursor += batch_size
        x, tm, lk, c2t, s2t, om = _collate_samples(batch, device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss, metrics = criterion(pred, tm, lk, c2t, s2t, om)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        last_metrics = {
            "loss": float(loss.detach().item()),
            "loss_mask": metrics["loss_mask"],
            "loss_kernel": metrics["loss_kernel"],
            "loss_orient": metrics["loss_orient"],
        }

    return last_metrics


def train_detector(cfg: DetTrainConfig) -> dict[str, Any]:
    """Train FP32 warm-up, optional QAT (q8/t2), evaluate, and export .ldet."""
    if cfg.quant_mode not in ("fp32", "q8", "t2"):
        raise ValueError(f"quant_mode must be 'fp32', 'q8', or 't2', got {cfg.quant_mode!r}")

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_cfg = SynthConfig(
        width=cfg.width,
        height=cfg.height,
        out_stride=cfg.out_stride,
    )
    train_len = max(64, cfg.batch_size * max(1, cfg.fp32_steps + cfg.qat_steps))
    train_ds = SynthDetDataset(length=train_len, cfg=synth_cfg, base_seed=cfg.seed)
    val_ds = SynthDetDataset(
        length=cfg.val_samples, cfg=synth_cfg, base_seed=cfg.seed + 100_000
    )
    val_samples = [val_ds[i] for i in range(cfg.val_samples)]

    criterion = DetLoss()

    # Phase 1: FP32 warm-up
    fp32_cfg = DetConfig.nano(quant_mode="fp32", out_stride=cfg.out_stride)
    fp32_model = LittleDet(fp32_cfg).to(device)
    fp32_train = _run_train_steps(
        fp32_model,
        train_ds,
        criterion,
        steps=cfg.fp32_steps,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        device=device,
        start_idx=0,
    )
    fp32_ckpt = out_dir / "fp32.pt"
    torch.save(
        {"config": fp32_cfg.dict(), "state_dict": fp32_model.state_dict()},
        fp32_ckpt,
    )
    fp32_metrics = evaluate_detector(fp32_model, val_samples, device=device)

    # Phase 2: Optional QAT warm-started from FP32
    qat_train: dict[str, float] | None = None
    quant_metrics: dict[str, float] | None = None
    quant_ckpt: Path | None = None
    export_model: LittleDet = fp32_model

    if cfg.quant_mode in ("q8", "t2"):
        q_cfg = DetConfig.nano(quant_mode=cfg.quant_mode, out_stride=cfg.out_stride)
        q_model = LittleDet(q_cfg).to(device)
        q_model.load_state_dict(fp32_model.state_dict())
        qat_train = _run_train_steps(
            q_model,
            train_ds,
            criterion,
            steps=cfg.qat_steps,
            batch_size=cfg.batch_size,
            lr=cfg.qat_lr,
            weight_decay=cfg.weight_decay,
            device=device,
            start_idx=cfg.fp32_steps * cfg.batch_size,
        )
        quant_ckpt = out_dir / f"{cfg.quant_mode}.pt"
        torch.save(
            {"config": q_cfg.dict(), "state_dict": q_model.state_dict()},
            quant_ckpt,
        )
        quant_metrics = evaluate_detector(q_model, val_samples, device=device)
        export_model = q_model

    ldet_path = out_dir / f"det_{cfg.quant_mode}.ldet"
    export_info = export_ldet(export_model, ldet_path)

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "device": str(device),
        "param_count": export_model.param_count(),
        "fp32_ckpt": str(fp32_ckpt),
        "quant_ckpt": str(quant_ckpt) if quant_ckpt is not None else None,
        "fp32_train": fp32_train,
        "fp32_metrics": fp32_metrics,
        "qat_train": qat_train,
        "quant_metrics": quant_metrics,
        "export": export_info,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def compare_q8_vs_t2(base_cfg: DetTrainConfig) -> dict[str, Any]:
    """Train and compare q8 vs t2 quantization from the same base config."""
    root = Path(base_cfg.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    q8_cfg = replace(base_cfg, quant_mode="q8", out_dir=str(root / "q8"))
    t2_cfg = replace(base_cfg, quant_mode="t2", out_dir=str(root / "t2"))

    q8_summary = train_detector(q8_cfg)
    t2_summary = train_detector(t2_cfg)

    comparison = {"q8": q8_summary, "t2": t2_summary}
    (root / "compare_q8_vs_t2.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return comparison


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export little-det text detector.")
    parser.add_argument(
        "--quant-mode",
        choices=("fp32", "q8", "t2"),
        default="q8",
        help="Target quantization mode (default: q8).",
    )
    parser.add_argument(
        "--compare-quant",
        action="store_true",
        help="Run both q8 and t2 training and write a comparison summary.",
    )
    parser.add_argument("--fp32-steps", type=int, default=200)
    parser.add_argument("--qat-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-stride", type=int, choices=(2, 4), default=2)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/det_nano")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    cfg = DetTrainConfig(
        quant_mode=args.quant_mode,
        out_stride=args.out_stride,
        fp32_steps=args.fp32_steps,
        qat_steps=args.qat_steps,
        batch_size=args.batch_size,
        width=args.width,
        height=args.height,
        val_samples=args.val_samples,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    result = compare_q8_vs_t2(cfg) if args.compare_quant else train_detector(cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False))
