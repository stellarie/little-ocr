"""Training, QAT, and quantization comparison pipeline for little-det."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .config import DetConfig
from .eval import evaluate_detector
from .export import export_ldet
from .loss import DetLoss
from .model import LittleDet
from .runtime import StandaloneDetector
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
    mask_weight: float = 2.0
    width: int = 320
    height: int = 180
    seed: int = 42
    val_samples: int = 32
    out_dir: str = "runs/det_nano"
    log_every: int = 10
    eval_every: int = 50
    bench_width: int = 640
    bench_height: int = 360
    bench_iters: int = 3
    bench_warmup: int = 1


class _JsonlLogger:
    """Append-only structured JSONL logger that flushes every record immediately."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> _JsonlLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _format_val_line(phase: str, step: int, metrics: dict[str, float]) -> str:
    return (
        f"[det][{phase}] val@{step} | "
        f"mask_dice={metrics['text_mask_dice']:.4f} | "
        f"kern_dice={metrics['line_kernel_dice']:.4f} | "
        f"ori_mae={metrics['orient_mae_deg']:.2f}deg | "
        f"hneg_fp={metrics['hard_neg_fp_rate']:.4f} | "
        f"line_mae={metrics['line_count_mae']:.2f}"
    )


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
    phase: str,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    start_idx: int = 0,
    log_every: int = 10,
    eval_every: int = 50,
    val_samples: list[DetSample] | None = None,
    logger: _JsonlLogger | None = None,
) -> dict[str, float]:
    """Run a fixed number of AdamW + CosineAnnealingLR steps with structured logging."""
    if steps <= 0:
        return {"loss": 0.0, "loss_mask": 0.0, "loss_kernel": 0.0, "loss_orient": 0.0}

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))

    n_ds = len(dataset)
    last_metrics = {"loss": 0.0, "loss_mask": 0.0, "loss_kernel": 0.0, "loss_orient": 0.0}
    cursor = start_idx
    t_phase_start = time.perf_counter()

    for step in range(1, steps + 1):
        t_step_start = time.perf_counter()
        batch = [dataset[(cursor + i) % n_ds] for i in range(batch_size)]
        cursor += batch_size
        x, tm, lk, c2t, s2t, om = _collate_samples(batch, device)

        step_lr = float(optimizer.param_groups[0]["lr"])
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss, metrics = criterion(pred, tm, lk, c2t, s2t, om)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))
        optimizer.step()
        scheduler.step()

        t_step_end = time.perf_counter()
        step_s = max(t_step_end - t_step_start, 1e-9)
        step_ms = step_s * 1000.0
        samples_per_sec = float(batch_size) / step_s
        elapsed_s = t_step_end - t_phase_start
        eta_s = (elapsed_s / float(step)) * float(steps - step)

        loss_val = float(loss.detach().item())
        last_metrics = {
            "loss": loss_val,
            "loss_mask": float(metrics["loss_mask"]),
            "loss_kernel": float(metrics["loss_kernel"]),
            "loss_orient": float(metrics["loss_orient"]),
        }

        should_log = (
            step == 1
            or step == steps
            or (log_every > 0 and step % log_every == 0)
        )
        if should_log:
            record = {
                "event": "train_step",
                "phase": phase,
                "step": step,
                "total_steps": steps,
                "lr": step_lr,
                "loss": loss_val,
                "loss_mask": last_metrics["loss_mask"],
                "loss_kernel": last_metrics["loss_kernel"],
                "loss_orient": last_metrics["loss_orient"],
                "grad_norm": grad_norm,
                "step_ms": step_ms,
                "samples_per_sec": samples_per_sec,
                "elapsed_s": elapsed_s,
                "eta_s": eta_s,
            }
            if logger is not None:
                logger.log(record)
            print(
                f"[det][{phase}] step {step}/{steps} | "
                f"loss={loss_val:.4f} "
                f"(mask={last_metrics['loss_mask']:.4f} "
                f"kern={last_metrics['loss_kernel']:.4f} "
                f"ori={last_metrics['loss_orient']:.4f}) | "
                f"lr={step_lr:.2e} | gnorm={grad_norm:.2f} | "
                f"{step_ms:.1f}ms ({samples_per_sec:.1f} img/s) | "
                f"eta={eta_s:.1f}s",
                flush=True,
            )

        if (
            eval_every > 0
            and val_samples is not None
            and step < steps
            and step % eval_every == 0
        ):
            val_metrics = evaluate_detector(model, val_samples, device=device)
            if logger is not None:
                logger.log(
                    {
                        "event": "val_eval",
                        "phase": phase,
                        "step": step,
                        "metrics": val_metrics,
                    }
                )
            print(_format_val_line(phase, step, val_metrics), flush=True)

    return last_metrics


@torch.no_grad()
def _verify_exported_ldet(
    model: LittleDet,
    ldet_path: Path,
    val_samples: list[DetSample],
    cfg: DetTrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Verify StandaloneDetector parity, memory footprint, and optional benchmark."""
    detector = StandaloneDetector(ldet_path)
    if val_samples:
        sample_img = val_samples[0].image
    else:
        rng = np.random.default_rng(cfg.seed)
        sample_img = rng.integers(0, 256, size=(cfg.height, cfg.width, 3), dtype=np.uint8)

    was_training = model.training
    model.eval()
    x_torch = (
        torch.from_numpy(sample_img)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )
    torch_out = model(x_torch)[0].cpu().numpy()
    if was_training:
        model.train()

    np_out = detector.predict(sample_img)
    parity_max_abs_diff = float(np.max(np.abs(torch_out - np_out)))
    memory_bytes = detector.memory_footprint_bytes()

    benchmark: dict[str, float] = {}
    if cfg.bench_iters > 0:
        benchmark = detector.benchmark(
            width=cfg.bench_width,
            height=cfg.bench_height,
            iters=cfg.bench_iters,
            warmup=cfg.bench_warmup,
        )

    return {
        "ldet_bytes": int(detector.file_bytes),
        "parity_max_abs_diff": parity_max_abs_diff,
        "memory_bytes": memory_bytes,
        "benchmark": benchmark,
    }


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

    criterion = DetLoss(mask_weight=cfg.mask_weight)
    metrics_path = out_dir / "metrics.jsonl"

    with _JsonlLogger(metrics_path) as logger:
        # Phase 1: FP32 warm-up
        fp32_cfg = DetConfig.nano(quant_mode="fp32", out_stride=cfg.out_stride)
        fp32_model = LittleDet(fp32_cfg).to(device)
        fp32_train = _run_train_steps(
            fp32_model,
            train_ds,
            criterion,
            phase="fp32",
            steps=cfg.fp32_steps,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            device=device,
            start_idx=0,
            log_every=cfg.log_every,
            eval_every=cfg.eval_every,
            val_samples=val_samples,
            logger=logger,
        )
        fp32_ckpt = out_dir / "fp32.pt"
        torch.save(
            {"config": fp32_cfg.dict(), "state_dict": fp32_model.state_dict()},
            fp32_ckpt,
        )
        fp32_metrics = evaluate_detector(fp32_model, val_samples, device=device)
        logger.log(
            {
                "event": "val_eval",
                "phase": "fp32",
                "step": cfg.fp32_steps,
                "metrics": fp32_metrics,
            }
        )
        print(_format_val_line("fp32", cfg.fp32_steps, fp32_metrics), flush=True)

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
                phase=cfg.quant_mode,
                steps=cfg.qat_steps,
                batch_size=cfg.batch_size,
                lr=cfg.qat_lr,
                weight_decay=cfg.weight_decay,
                device=device,
                start_idx=cfg.fp32_steps * cfg.batch_size,
                log_every=cfg.log_every,
                eval_every=cfg.eval_every,
                val_samples=val_samples,
                logger=logger,
            )
            quant_ckpt = out_dir / f"{cfg.quant_mode}.pt"
            torch.save(
                {"config": q_cfg.dict(), "state_dict": q_model.state_dict()},
                quant_ckpt,
            )
            quant_metrics = evaluate_detector(q_model, val_samples, device=device)
            logger.log(
                {
                    "event": "val_eval",
                    "phase": cfg.quant_mode,
                    "step": cfg.qat_steps,
                    "metrics": quant_metrics,
                }
            )
            print(_format_val_line(cfg.quant_mode, cfg.qat_steps, quant_metrics), flush=True)
            export_model = q_model

        ldet_path = out_dir / f"det_{cfg.quant_mode}.ldet"
        export_info = export_ldet(export_model, ldet_path)
        verify_info = _verify_exported_ldet(
            export_model,
            ldet_path,
            val_samples,
            cfg,
            device,
        )
        logger.log(
            {
                "event": "export_verify",
                "quant_mode": cfg.quant_mode,
                "ldet_bytes": verify_info["ldet_bytes"],
                "export_info": export_info,
                "parity_max_abs_diff": verify_info["parity_max_abs_diff"],
                "memory_bytes": verify_info["memory_bytes"],
                "benchmark": verify_info["benchmark"],
            }
        )
        bench_str = ""
        if verify_info["benchmark"]:
            b = verify_info["benchmark"]
            bench_str = f" | bench={b['mean_ms']:.1f}ms ({b['fps']:.1f} fps)"
        print(
            f"[det][export:{cfg.quant_mode}] size={verify_info['ldet_bytes']}B | "
            f"parity_max_diff={verify_info['parity_max_abs_diff']:.2e} | "
            f"ram={verify_info['memory_bytes']['unpacked_weights_bytes']}B{bench_str}",
            flush=True,
        )

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "device": str(device),
        "param_count": export_model.param_count(),
        "fp32_ckpt": str(fp32_ckpt),
        "quant_ckpt": str(quant_ckpt) if quant_ckpt is not None else None,
        "metrics_jsonl": str(metrics_path),
        "fp32_train": fp32_train,
        "fp32_metrics": fp32_metrics,
        "qat_train": qat_train,
        "quant_metrics": quant_metrics,
        "export": export_info,
        "verify": verify_info,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def _compute_deltas(
    quant_metrics: dict[str, float],
    fp32_metrics: dict[str, float],
) -> dict[str, float]:
    return {
        "delta_mask_dice": float(quant_metrics["text_mask_dice"] - fp32_metrics["text_mask_dice"]),
        "delta_kernel_dice": float(
            quant_metrics["line_kernel_dice"] - fp32_metrics["line_kernel_dice"]
        ),
        "delta_orient_mae_deg": float(
            quant_metrics["orient_mae_deg"] - fp32_metrics["orient_mae_deg"]
        ),
    }


def _select_shootout_winner(
    q8_metrics: dict[str, float],
    t2_metrics: dict[str, float],
    q8_bytes: int,
    t2_bytes: int,
) -> tuple[str, str]:
    q8_score = (
        q8_metrics["text_mask_dice"]
        + q8_metrics["line_kernel_dice"]
        - 0.01 * q8_metrics["orient_mae_deg"]
    )
    t2_score = (
        t2_metrics["text_mask_dice"]
        + t2_metrics["line_kernel_dice"]
        - 0.01 * t2_metrics["orient_mae_deg"]
    )
    if abs(q8_score - t2_score) <= 1e-4:
        winner = "t2" if t2_bytes <= q8_bytes else "q8"
        reason = f"quality tie (score {q8_score:.4f} vs {t2_score:.4f}); smaller .ldet wins"
    elif q8_score > t2_score:
        winner = "q8"
        reason = f"higher quality score ({q8_score:.4f} vs {t2_score:.4f})"
    else:
        winner = "t2"
        reason = f"higher quality score ({t2_score:.4f} vs {q8_score:.4f})"
    return winner, reason


def _format_shootout_table(
    fp32_metrics: dict[str, float],
    q8_summary: dict[str, Any],
    t2_summary: dict[str, Any],
    q8_deltas: dict[str, float],
    t2_deltas: dict[str, float],
    winner: str,
    winner_reason: str,
) -> str:
    q8_m = q8_summary["quant_metrics"]
    t2_m = t2_summary["quant_metrics"]
    q8_v = q8_summary["verify"]
    t2_v = t2_summary["verify"]

    rows = [
        ("Variant", "Size (B)", "Mask Dice", "Kern Dice", "Ori MAE", "HNeg FP", "Line MAE", "Parity Diff", "RAM (B)"),
        (
            "FP32",
            "-",
            f"{fp32_metrics['text_mask_dice']:.4f}",
            f"{fp32_metrics['line_kernel_dice']:.4f}",
            f"{fp32_metrics['orient_mae_deg']:.2f}deg",
            f"{fp32_metrics['hard_neg_fp_rate']:.4f}",
            f"{fp32_metrics['line_count_mae']:.2f}",
            "-",
            "-",
        ),
        (
            "q8",
            f"{q8_v['ldet_bytes']}",
            f"{q8_m['text_mask_dice']:.4f} ({q8_deltas['delta_mask_dice']:+.4f})",
            f"{q8_m['line_kernel_dice']:.4f} ({q8_deltas['delta_kernel_dice']:+.4f})",
            f"{q8_m['orient_mae_deg']:.2f}deg ({q8_deltas['delta_orient_mae_deg']:+.2f})",
            f"{q8_m['hard_neg_fp_rate']:.4f}",
            f"{q8_m['line_count_mae']:.2f}",
            f"{q8_v['parity_max_abs_diff']:.2e}",
            f"{q8_v['memory_bytes']['unpacked_weights_bytes']}",
        ),
        (
            "t2",
            f"{t2_v['ldet_bytes']}",
            f"{t2_m['text_mask_dice']:.4f} ({t2_deltas['delta_mask_dice']:+.4f})",
            f"{t2_m['line_kernel_dice']:.4f} ({t2_deltas['delta_kernel_dice']:+.4f})",
            f"{t2_m['orient_mae_deg']:.2f}deg ({t2_deltas['delta_orient_mae_deg']:+.2f})",
            f"{t2_m['hard_neg_fp_rate']:.4f}",
            f"{t2_m['line_count_mae']:.2f}",
            f"{t2_v['parity_max_abs_diff']:.2e}",
            f"{t2_v['memory_bytes']['unpacked_weights_bytes']}",
        ),
    ]

    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    header_line = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(widths))) + " |"
        for r in rows[1:]
    ]
    return "\n".join(
        [
            "",
            "=== little-det q8 vs t2 Shootout ===",
            header_line,
            sep_line,
            *body_lines,
            f"Winner: {winner} ({winner_reason})",
            "",
        ]
    )


def compare_q8_vs_t2(base_cfg: DetTrainConfig) -> dict[str, Any]:
    """Train and compare q8 vs t2 quantization from the same base config."""
    root = Path(base_cfg.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    q8_cfg = replace(base_cfg, quant_mode="q8", out_dir=str(root / "q8"))
    t2_cfg = replace(base_cfg, quant_mode="t2", out_dir=str(root / "t2"))

    print("[det][shootout] Starting q8 run...", flush=True)
    q8_summary = train_detector(q8_cfg)
    print("[det][shootout] Starting t2 run...", flush=True)
    t2_summary = train_detector(t2_cfg)

    fp32_metrics = q8_summary["fp32_metrics"]
    q8_deltas = _compute_deltas(q8_summary["quant_metrics"], q8_summary["fp32_metrics"])
    t2_deltas = _compute_deltas(t2_summary["quant_metrics"], t2_summary["fp32_metrics"])
    winner, winner_reason = _select_shootout_winner(
        q8_summary["quant_metrics"],
        t2_summary["quant_metrics"],
        q8_summary["verify"]["ldet_bytes"],
        t2_summary["verify"]["ldet_bytes"],
    )
    table = _format_shootout_table(
        fp32_metrics=fp32_metrics,
        q8_summary=q8_summary,
        t2_summary=t2_summary,
        q8_deltas=q8_deltas,
        t2_deltas=t2_deltas,
        winner=winner,
        winner_reason=winner_reason,
    )
    print(table, flush=True)

    shootout_summary: dict[str, Any] = {
        "fp32_metrics": fp32_metrics,
        "q8": {
            "metrics": q8_summary["quant_metrics"],
            "deltas_vs_fp32": q8_deltas,
            "export": q8_summary["export"],
            "verify": q8_summary["verify"],
        },
        "t2": {
            "metrics": t2_summary["quant_metrics"],
            "deltas_vs_fp32": t2_deltas,
            "export": t2_summary["export"],
            "verify": t2_summary["verify"],
        },
        "winner": winner,
        "winner_reason": winner_reason,
        "table": table,
    }
    (root / "shootout_summary.json").write_text(
        json.dumps(shootout_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    comparison = {
        "q8": q8_summary,
        "t2": t2_summary,
        "shootout": shootout_summary,
    }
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
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--bench-iters", type=int, default=3)
    parser.add_argument("--mask-weight", type=float, default=2.0)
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
        log_every=args.log_every,
        eval_every=args.eval_every,
        bench_iters=args.bench_iters,
        mask_weight=args.mask_weight,
    )
    result = compare_q8_vs_t2(cfg) if args.compare_quant else train_detector(cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False))
