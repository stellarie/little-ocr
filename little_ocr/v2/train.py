"""Training loop, schedules, and telemetry for little-ocr v2."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import RecogniserV2
from .quant import ternary_quantize


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    batch_size: int = 64
    total_steps: int = 1875
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.10
    grad_clip: float = 1.0
    margin_start: float = 0.0
    margin_end: float = 0.15
    margin_ramp_frac: float = 0.4
    seed: int = 42
    log_every: int = 0
    log_prefix: str = ""


def cosine_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.10,
) -> float:
    """Linear warmup followed by complete cosine decay to ``min_lr_frac * peak_lr``."""
    total_steps = max(1, int(total_steps))
    step = max(0, min(int(step), total_steps - 1))
    warmup_steps = int(round(total_steps * warmup_frac))
    min_lr = peak_lr * min_lr_frac

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)

    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def cosface_margin(
    step: int,
    total_steps: int,
    margin_start: float = 0.0,
    margin_end: float = 0.15,
    ramp_frac: float = 0.4,
) -> float:
    """Linear ramp from ``margin_start`` to ``margin_end`` over ``ramp_frac`` of training."""
    if ramp_frac <= 0.0:
        return float(margin_end)
    total_steps = max(1, int(total_steps))
    ramp_steps = max(1, int(round(total_steps * ramp_frac)))
    progress = min(1.0, max(0.0, float(step) / float(ramp_steps)))
    return float(margin_start + (margin_end - margin_start) * progress)


@torch.no_grad()
def compute_telemetry(
    model: RecogniserV2,
    emb: torch.Tensor,
    grad_norm: float,
) -> dict[str, float]:
    """Compute representation collapse, gradient norm, and ternary zero-rate telemetry."""
    if emb.ndim >= 2 and emb.shape[0] > 1:
        emb_std = float(emb.detach().float().std(dim=0, unbiased=False).mean().item())
    else:
        emb_std = 0.0

    t2_zero_rate = 0.0
    if getattr(model.cfg, "ternary", False):
        zeros = 0
        total = 0
        for _, layer in model.quant_linears():
            codes, _ = ternary_quantize(layer.weight)
            zeros += int((codes == 0).sum().item())
            total += int(codes.numel())
        if total > 0:
            t2_zero_rate = float(zeros) / float(total)

    return {
        "emb_std": emb_std,
        "grad_norm": float(grad_norm),
        "t2_zero_rate": t2_zero_rate,
    }


def train_steps(
    model: RecogniserV2,
    samples_x: torch.Tensor,
    samples_y: torch.Tensor,
    cfg: TrainConfig | None = None,
) -> dict:
    """Deterministic PyTorch training loop with AdamW, cosine LR, and CosFace ramp."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    device = samples_x.device
    n_samples = samples_x.shape[0]
    batch_size = min(cfg.batch_size, n_samples)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
    )

    model.train()
    history: list[dict[str, float]] = []
    initial_loss = 0.0
    last_step_loss = 0.0
    last_telemetry: dict[str, float] = {
        "emb_std": 0.0,
        "grad_norm": 0.0,
        "t2_zero_rate": 0.0,
    }

    t0 = time.perf_counter()
    ema_loss: float | None = None
    ema_acc: float | None = None
    for step in range(cfg.total_steps):
        if batch_size == n_samples:
            bx, by = samples_x, samples_y
        else:
            idx = torch.randint(0, n_samples, (batch_size,), generator=gen).to(device)
            bx, by = samples_x[idx], samples_y[idx]

        lr = cosine_lr(
            step,
            cfg.total_steps,
            cfg.lr,
            warmup_frac=cfg.warmup_frac,
            min_lr_frac=cfg.min_lr_frac,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        margin = cosface_margin(
            step,
            cfg.total_steps,
            margin_start=cfg.margin_start,
            margin_end=cfg.margin_end,
            ramp_frac=cfg.margin_ramp_frac,
        )

        optimizer.zero_grad(set_to_none=True)
        logits, emb = model(bx, targets=by, margin=margin)
        loss = F.cross_entropy(logits, by)
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        )
        optimizer.step()

        step_loss = float(loss.item())
        step_acc = float((logits.detach().argmax(dim=-1) == by).float().mean().item())
        ema_loss = step_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * step_loss
        ema_acc = step_acc if ema_acc is None else 0.95 * ema_acc + 0.05 * step_acc
        if step == 0:
            initial_loss = step_loss
        last_step_loss = step_loss
        last_telemetry = compute_telemetry(model, emb, grad_norm)
        history.append(
            {
                "step": float(step),
                "loss": step_loss,
                "lr": lr,
                "margin": margin,
                **last_telemetry,
            }
        )
        if cfg.log_every > 0 and (
            (step + 1) % cfg.log_every == 0 or (step + 1) == cfg.total_steps
        ):
            done = step + 1
            elapsed = max(time.perf_counter() - t0, 1e-6)
            sps = (done * batch_size) / elapsed
            rem_sec = (elapsed / done) * (cfg.total_steps - done)
            ep = (done * batch_size) / max(n_samples, 1)

            def _fmt_sec(sec: float) -> str:
                if sec >= 3600:
                    return f"{int(sec // 3600)}h{int((sec % 3600) // 60):02d}m"
                if sec >= 60:
                    return f"{int(sec // 60)}m{int(sec % 60):02d}s"
                return f"{sec:.0f}s"

            prefix = cfg.log_prefix or "train"
            z_part = (
                f" | z {last_telemetry['t2_zero_rate'] * 100:.1f}%"
                if model.cfg.ternary
                else ""
            )
            print(
                f"[{prefix}] step {done}/{cfg.total_steps} (ep {ep:.2f}) | "
                f"loss {step_loss:.4f} (ema {ema_loss:.4f}) | "
                f"acc {ema_acc * 100:.1f}% | lr {lr:.2e} | m {margin:.3f} | "
                f"std {last_telemetry['emb_std']:.4f} | gn {grad_norm:.2f}{z_part} | "
                f"{sps:.0f} smp/s | elap {_fmt_sec(elapsed)} | eta {_fmt_sec(rem_sec)}",
                flush=True,
            )

    model.eval()
    eval_bs = 256
    total_loss = 0.0
    total_correct = 0
    with torch.no_grad():
        for start in range(0, n_samples, eval_bs):
            end = min(start + eval_bs, n_samples)
            bx = samples_x[start:end]
            by = samples_y[start:end]
            logits, _ = model(bx)
            total_loss += float(F.cross_entropy(logits, by, reduction="sum").item())
            total_correct += int((logits.argmax(dim=-1) == by).sum().item())
    final_loss = total_loss / max(n_samples, 1)
    final_acc = total_correct / max(n_samples, 1)

    return {
        "initial_loss": initial_loss,
        "last_step_loss": last_step_loss,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "telemetry": last_telemetry,
        "history": history,
    }
