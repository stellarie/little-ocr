"""Overfitting-safe fp32 -> t2 QAT hill-climbing via distillation, label smoothing, and EMA."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval import evaluate_arms
from .model import RecogniserV2, V2Config
from .render import AugmentConfig, discover_cjk_fonts
from .shootout import build_dataset, filter_cjk_fonts, select_cjk_chars, split_fonts
from .train import (
    TrainConfig,
    build_hard_pair_lookup,
    build_param_groups,
    compute_hard_pair_loss,
    compute_telemetry,
    cosface_margin,
    eval_subset_indices,
    format_duration,
    set_param_group_lrs,
    train_steps,
)


@dataclass(frozen=True)
class DistillConfig:
    """Hyperparameters for fp32-to-t2 distilled QAT with label smoothing and EMA."""

    label_smoothing: float = 0.05
    kl_weight: float = 0.5
    kl_temp: float = 2.0
    cos_weight: float = 0.5
    ema_decay: float = 0.995
    freeze_t2_frac: float = 0.0


class ModelEMA:
    """Lightweight exponential moving average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"ema decay must be in [0, 1), got {decay}")
        self._model = model
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module | None = None) -> None:
        """Update shadow weights from ``model`` (or the bound model if omitted)."""
        target = self._model if model is None else model
        self.num_updates += 1
        d = self.decay
        for k, v in target.state_dict().items():
            src = v.detach()
            if k not in self.shadow:
                self.shadow[k] = src.clone()
            elif src.is_floating_point():
                self.shadow[k].mul_(d).add_(src, alpha=1.0 - d)
            else:
                self.shadow[k].copy_(src)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        """Load the EMA shadow weights into ``model``."""
        model.load_state_dict(self.shadow, strict=True)


@torch.no_grad()
def _eval_acc_and_loss(
    model: RecogniserV2,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Compute (accuracy, cross-entropy loss) in chunks."""
    model.eval()
    n = x.shape[0]
    correct = 0
    total_loss = 0.0
    for start in range(0, n, batch_size):
        bx = x[start : start + batch_size]
        by = y[start : start + batch_size]
        logits, _ = model(bx)
        correct += int((logits.argmax(dim=-1) == by).sum().item())
        total_loss += float(F.cross_entropy(logits, by, reduction="sum").item())
    denom = float(max(1, n))
    return float(correct) / denom, total_loss / denom


@torch.no_grad()
def _mean_embedding_cosine(
    teacher: RecogniserV2,
    student: RecogniserV2,
    x: torch.Tensor,
    batch_size: int = 512,
) -> float:
    """Compute mean cosine similarity between teacher and student embeddings."""
    teacher.eval()
    student.eval()
    n = x.shape[0]
    total_cos = 0.0
    for start in range(0, n, batch_size):
        bx = x[start : start + batch_size]
        _, emb_t = teacher(bx)
        _, emb_s = student(bx)
        total_cos += float(F.cosine_similarity(emb_s, emb_t, dim=-1).sum().item())
    return total_cos / float(max(1, n))


def train_distilled_qat(
    teacher_fp32: RecogniserV2,
    student_t2: RecogniserV2,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    train_cfg: TrainConfig | None = None,
    distill_cfg: DistillConfig | None = None,
    sample_pool: torch.Tensor | None = None,
    hard_pairs: Sequence[tuple[int, int]] | None = None,
    hard_pair_weight: float = 0.0,
    hard_pair_margin: float = 2.0,
    eval_train_max_samples: int | None = None,
) -> dict:
    """Warm-start ``student_t2`` from ``teacher_fp32`` and run distilled QAT with EMA."""
    train_cfg = train_cfg or TrainConfig()
    distill_cfg = distill_cfg or DistillConfig()
    if train_cfg.num_threads is not None:
        torch.set_num_threads(train_cfg.num_threads)

    torch.manual_seed(train_cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(train_cfg.seed)

    # Warm-start student from teacher weights.
    student_t2.load_state_dict(teacher_fp32.state_dict(), strict=True)
    teacher_fp32.eval()

    device = x_train.device
    n_samples = x_train.shape[0]
    batch_size = min(train_cfg.batch_size, n_samples)

    param_groups, trainable_params, saved_requires_grad = build_param_groups(
        student_t2,
        lr=train_cfg.lr,
        backbone_lr=train_cfg.backbone_lr,
        freeze_backbone=train_cfg.freeze_backbone,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
    )
    ema = ModelEMA(student_t2, decay=distill_cfg.ema_decay)

    n_classes = int(student_t2.head.weight.shape[0])
    pair_lookup = (
        build_hard_pair_lookup(n_classes, hard_pairs, device)
        if hard_pair_weight > 0.0 and hard_pairs
        else None
    )

    student_t2.train()
    history: list[dict[str, float]] = []
    initial_loss = 0.0
    last_step_loss = 0.0
    last_telemetry: dict[str, float] = {
        "emb_std": 0.0,
        "grad_norm": 0.0,
        "t2_zero_rate": 0.0,
    }

    t = float(distill_cfg.kl_temp)
    kl_w = float(distill_cfg.kl_weight)
    cos_w = float(distill_cfg.cos_weight)
    ls = float(distill_cfg.label_smoothing)
    freeze_t2_frac = float(distill_cfg.freeze_t2_frac)
    freeze_t2_step: int | None = (
        int((1.0 - freeze_t2_frac) * train_cfg.total_steps)
        if freeze_t2_frac > 0.0
        else None
    )
    telemetry_every = max(1, int(train_cfg.telemetry_every))
    t0 = time.perf_counter()
    ema_loss: float | None = None
    ema_acc: float | None = None
    frozen_t2_saved: list[tuple[nn.Parameter, bool]] = []

    try:
        for step in range(train_cfg.total_steps):
            if freeze_t2_step is not None and step == freeze_t2_step:
                with torch.no_grad():
                    for name, mod in student_t2.quant_linears():
                        w_key = f"{name}.weight"
                        if w_key in ema.shadow:
                            mod.weight.copy_(ema.shadow[w_key])
                        frozen_t2_saved.append((mod.weight, mod.weight.requires_grad))
                        mod.weight.requires_grad_(False)
                trainable_params = [p for p in trainable_params if p.requires_grad]
            if batch_size == n_samples:
                bx, by = x_train, y_train
            else:
                if sample_pool is not None:
                    pool_idx = torch.randint(0, sample_pool.shape[0], (batch_size,), generator=gen)
                    idx = sample_pool[pool_idx.to(sample_pool.device)].to(device)
                else:
                    idx = torch.randint(0, n_samples, (batch_size,), generator=gen).to(device)
                bx, by = x_train[idx], y_train[idx]

            lr = set_param_group_lrs(
                optimizer,
                step,
                train_cfg.total_steps,
                train_cfg.lr,
                warmup_frac=train_cfg.warmup_frac,
                min_lr_frac=train_cfg.min_lr_frac,
            )

            margin = cosface_margin(
                step,
                train_cfg.total_steps,
                margin_start=train_cfg.margin_start,
                margin_end=train_cfg.margin_end,
                ramp_frac=train_cfg.margin_ramp_frac,
                delay_frac=train_cfg.margin_delay_frac,
            )

            with torch.no_grad():
                logits_t, emb_t = teacher_fp32(bx)

            optimizer.zero_grad(set_to_none=True)
            logits_s, emb_s = student_t2(bx, targets=by, margin=margin)

            ce_loss = F.cross_entropy(logits_s, by, label_smoothing=ls)
            log_p_s = F.log_softmax(logits_s / t, dim=-1)
            p_t = F.softmax(logits_t / t, dim=-1)
            kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)
            cos_loss = (1.0 - F.cosine_similarity(emb_s, emb_t, dim=-1)).mean()

            loss = (1.0 - kl_w) * ce_loss + kl_w * kl_loss + cos_w * cos_loss
            if hard_pair_weight > 0.0 and pair_lookup is not None:
                pair_loss = compute_hard_pair_loss(
                    logits_s, by, pair_lookup, margin=hard_pair_margin
                )
                if pair_loss is not None:
                    loss = loss + hard_pair_weight * pair_loss
            loss.backward()

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, train_cfg.grad_clip).item()
            )
            optimizer.step()
            ema.update(student_t2)

            step_loss = float(loss.detach().item())
            step_ce_loss = float(ce_loss.detach().item())
            step_kl_loss = float(kl_loss.detach().item())
            step_cos_loss = float(cos_loss.detach().item())
            step_acc = float((logits_s.detach().argmax(dim=-1) == by).float().mean().item())
            ema_loss = step_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * step_loss
            ema_acc = step_acc if ema_acc is None else 0.95 * ema_acc + 0.05 * step_acc
            if step == 0:
                initial_loss = step_loss
            last_step_loss = step_loss
            is_log_step = train_cfg.log_every > 0 and (
                (step + 1) % train_cfg.log_every == 0 or (step + 1) == train_cfg.total_steps
            )
            if (
                step % telemetry_every == 0
                or is_log_step
                or step == train_cfg.total_steps - 1
            ):
                last_telemetry = compute_telemetry(student_t2, emb_s, grad_norm)
            history.append(
                {
                    "step": float(step),
                    "loss": step_loss,
                    "ce_loss": step_ce_loss,
                    "kl_loss": step_kl_loss,
                    "cos_loss": step_cos_loss,
                    "lr": lr,
                    "margin": margin,
                    **last_telemetry,
                }
            )
            if is_log_step:
                done = step + 1
                elapsed = max(time.perf_counter() - t0, 1e-6)
                sps = (done * batch_size) / elapsed
                rem_sec = (elapsed / done) * (train_cfg.total_steps - done)
                ep = (done * batch_size) / max(n_samples, 1)
                prefix = train_cfg.log_prefix or "distill"
                z_part = (
                    f" | z {last_telemetry['t2_zero_rate'] * 100:.1f}%"
                    if student_t2.cfg.ternary
                    and getattr(student_t2.cfg, "quant_mode", "t2") == "t2"
                    else ""
                )
                print(
                    f"[{prefix}] step {done}/{train_cfg.total_steps} (ep {ep:.2f}) | "
                    f"loss {step_loss:.4f} (ema {ema_loss:.4f}) | "
                    f"ce {step_ce_loss:.4f} | kl {step_kl_loss:.4f} | cos {step_cos_loss:.4f} | "
                    f"acc {ema_acc * 100:.1f}% | lr {lr:.2e} | m {margin:.3f} | "
                    f"std {last_telemetry['emb_std']:.4f} | gn {grad_norm:.2f}{z_part} | "
                    f"{sps:.0f} smp/s | elap {format_duration(elapsed)} | eta {format_duration(rem_sec)}",
                    flush=True,
                )
    finally:
        for p, orig_req_grad in frozen_t2_saved:
            p.requires_grad_(orig_req_grad)
        for p, orig_req_grad in saved_requires_grad:
            p.requires_grad_(orig_req_grad)

    # Apply EMA shadow weights for clean evaluation.
    ema.apply_to(student_t2)
    student_t2.eval()
    eval_idx = eval_subset_indices(n_samples, eval_train_max_samples)
    if eval_idx is not None and eval_idx.numel() == 0:
        final_acc = 0.0
        final_loss = last_step_loss
        teacher_student_cos = 0.0
    else:
        if eval_idx is not None:
            idx_dev = eval_idx.to(device)
            x_eval = x_train[idx_dev]
            y_eval = y_train[idx_dev]
        else:
            x_eval = x_train
            y_eval = y_train
        final_acc, final_loss = _eval_acc_and_loss(student_t2, x_eval, y_eval)
        teacher_student_cos = _mean_embedding_cosine(teacher_fp32, student_t2, x_eval)

    return {
        "initial_loss": initial_loss,
        "last_step_loss": last_step_loss,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "teacher_student_cos": teacher_student_cos,
        "ema_updates": ema.num_updates,
        "telemetry": last_telemetry,
        "history": history,
    }


def run_hillclimb_50(
    teacher_steps: int = 250,
    qat_steps: int = 250,
    batch_size: int = 64,
    teacher_lr: float = 2e-3,
    qat_lr: float = 1e-3,
    train_per_class: int = 40,
    val_per_class: int = 10,
    seed: int = 42,
    distill_cfg: DistillConfig | None = None,
    out_path: Path | None = None,
) -> dict:
    """Run a 50-class unseen-font comparison: baseline warm-start vs distilled+EMA QAT."""
    t0_total = time.perf_counter()
    distill_cfg = distill_cfg or DistillConfig()
    n_classes = 50

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts)
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    chars = select_cjk_chars(n_classes, cjk_fonts)

    aug_cfg = AugmentConfig()
    t0_data = time.perf_counter()
    x_train, y_train = build_dataset(
        chars, train_fonts, train_per_class, seed=seed, aug_cfg=aug_cfg
    )
    x_val, y_val = build_dataset(
        chars, val_fonts, val_per_class, seed=seed + 1000, aug_cfg=aug_cfg
    )
    data_sec = time.perf_counter() - t0_data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)

    # 1. Train fp32 teacher
    torch.manual_seed(seed)
    teacher_fp32 = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=False)).to(device)
    teacher_cfg = TrainConfig(
        lr=teacher_lr,
        batch_size=batch_size,
        total_steps=teacher_steps,
        seed=seed,
    )
    t0_teacher = time.perf_counter()
    res_teacher = train_steps(teacher_fp32, x_train, y_train, cfg=teacher_cfg)
    teacher_sec = time.perf_counter() - t0_teacher

    qat_cfg = TrainConfig(
        lr=qat_lr,
        batch_size=batch_size,
        total_steps=qat_steps,
        margin_start=0.15,
        margin_end=0.15,
        seed=seed,
    )

    # 2. Baseline warm-start QAT (no distillation, no EMA)
    torch.manual_seed(seed)
    student_base = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=True)).to(device)
    student_base.load_state_dict(teacher_fp32.state_dict(), strict=True)
    t0_base = time.perf_counter()
    res_base = train_steps(student_base, x_train, y_train, cfg=qat_cfg)
    base_sec = time.perf_counter() - t0_base

    # 3. Distilled + label smoothing + EMA QAT
    torch.manual_seed(seed)
    student_distill = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=True)).to(device)
    t0_distill = time.perf_counter()
    res_distill = train_distilled_qat(
        teacher_fp32,
        student_distill,
        x_train,
        y_train,
        train_cfg=qat_cfg,
        distill_cfg=distill_cfg,
    )
    distill_sec = time.perf_counter() - t0_distill

    # Evaluate on unseen held-out fonts
    val_base = evaluate_arms(teacher_fp32, student_base, x_val, y_val)
    val_distill = evaluate_arms(teacher_fp32, student_distill, x_val, y_val)

    teacher_train_acc = float(res_teacher["final_acc"])
    base_train_acc = float(res_base["final_acc"])
    distill_train_acc = float(res_distill["final_acc"])

    summary = {
        "n_classes": n_classes,
        "device": str(device),
        "seed": seed,
        "n_train_fonts": len(train_fonts),
        "n_val_fonts": len(val_fonts),
        "train_fonts": [Path(p).name for p in train_fonts],
        "val_fonts": [Path(p).name for p in val_fonts],
        "teacher_steps": teacher_steps,
        "qat_steps": qat_steps,
        "distill_cfg": asdict(distill_cfg),
        "teacher": {
            "train_acc": teacher_train_acc,
            "val_acc": val_base["fp32_acc"],
            "overfit_gap": teacher_train_acc - val_base["fp32_acc"],
            "telemetry": res_teacher["telemetry"],
        },
        "baseline_warm_qat": {
            "train_acc": base_train_acc,
            "val_t2_acc": val_base["t2_acc"],
            "val_q8_acc": val_base["q8_acc"],
            "t2_drop": val_base["t2_drop"],
            "q8_drop": val_base["q8_drop"],
            "overfit_gap": base_train_acc - val_base["t2_acc"],
            "telemetry": res_base["telemetry"],
        },
        "distilled_ema_qat": {
            "train_acc": distill_train_acc,
            "val_t2_acc": val_distill["t2_acc"],
            "val_q8_acc": val_distill["q8_acc"],
            "t2_drop": val_distill["t2_drop"],
            "q8_drop": val_distill["q8_drop"],
            "overfit_gap": distill_train_acc - val_distill["t2_acc"],
            "teacher_student_cos": res_distill["teacher_student_cos"],
            "telemetry": res_distill["telemetry"],
        },
        "delta_val_t2_acc": val_distill["t2_acc"] - val_base["t2_acc"],
        "delta_val_q8_acc": val_distill["q8_acc"] - val_base["q8_acc"],
        "timings_sec": {
            "data": round(data_sec, 2),
            "teacher": round(teacher_sec, 2),
            "baseline_qat": round(base_sec, 2),
            "distilled_qat": round(distill_sec, 2),
            "total": round(time.perf_counter() - t0_total, 2),
        },
    }

    target_path = out_path or (Path(__file__).resolve().parents[2] / "runs" / "v2_hillclimb_50.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 50-class unseen-font distilled+EMA QAT hill-climb")
    parser.add_argument("--teacher-steps", type=int, default=250)
    parser.add_argument("--qat-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_hillclimb_50(
        teacher_steps=args.teacher_steps,
        qat_steps=args.qat_steps,
        batch_size=args.batch_size,
        seed=args.seed,
        out_path=args.out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
