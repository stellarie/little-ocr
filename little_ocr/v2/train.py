"""Training loop, schedules, and telemetry for little-ocr v2."""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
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
    jepa_lambda: float = 0.0
    jepa_mask_ratio: float = 0.25
    jepa_cross_view: bool = True
    jepa_every: int = 4
    jepa_batch_frac: float = 0.5
    jepa_predictor: bool = True
    margin_delay_frac: float = 0.0
    freeze_backbone: bool = False
    backbone_lr: float | None = None
    num_threads: int | None = None
    telemetry_every: int = 50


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
    delay_frac: float = 0.0,
) -> float:
    """Linear ramp from ``margin_start`` to ``margin_end`` over ``ramp_frac`` of training."""
    total_steps = max(1, int(total_steps))
    delay_steps = int(round(total_steps * max(0.0, delay_frac)))
    if step < delay_steps:
        return float(margin_start)
    if ramp_frac <= 0.0:
        return float(margin_end)
    ramp_steps = max(1, int(round(total_steps * ramp_frac)))
    progress = min(1.0, max(0.0, float(step - delay_steps) / float(ramp_steps)))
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


def format_duration(sec: float) -> str:
    """Format elapsed or remaining seconds concisely for training logs."""
    if sec >= 3600:
        return f"{int(sec // 3600)}h{int((sec % 3600) // 60):02d}m"
    if sec >= 60:
        return f"{int(sec // 60)}m{int(sec % 60):02d}s"
    return f"{sec:.0f}s"


def build_oversample_pool(
    y_train: torch.Tensor,
    hard_class_ids: Sequence[int] | set[int],
    oversample_factor: int = 1,
) -> torch.Tensor | None:
    """Return a 1D index pool repeating hard-class samples, or None if inactive."""
    if oversample_factor <= 1 or not hard_class_ids:
        return None
    hard_set = {int(c) for c in hard_class_ids}
    labels = y_train.detach().cpu().tolist()
    hard_indices = [i for i, lbl in enumerate(labels) if int(lbl) in hard_set]
    if not hard_indices:
        return None
    pool = list(range(len(labels))) + hard_indices * (oversample_factor - 1)
    return torch.tensor(pool, dtype=torch.long)


def build_hard_pair_lookup(
    n_classes: int,
    hard_pairs: Sequence[tuple[int, int]] | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Build a symmetric class->partner lookup tensor (-1 for unpaired classes)."""
    if n_classes <= 0 or not hard_pairs:
        return None
    valid_pairs: list[tuple[int, int]] = []
    for a, b in hard_pairs:
        ia, ib = int(a), int(b)
        if 0 <= ia < n_classes and 0 <= ib < n_classes and ia != ib:
            valid_pairs.append((ia, ib))
    if not valid_pairs:
        return None
    lookup = torch.full((n_classes,), -1, dtype=torch.long, device=device)
    for ia, ib in valid_pairs:
        lookup[ia] = ib
        lookup[ib] = ia
    return lookup


def compute_hard_pair_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pair_lookup: torch.Tensor | None,
    margin: float = 2.0,
) -> torch.Tensor | None:
    """Compute softplus margin loss separating paired hard classes in a batch."""
    if pair_lookup is None or targets.numel() == 0:
        return None
    partners = pair_lookup[targets]
    mask = partners >= 0
    if not bool(mask.any().item()):
        return None
    return F.softplus(logits[mask, partners[mask]] - logits[mask, targets[mask]] + margin).mean()


def build_param_groups(
    model: RecogniserV2,
    lr: float,
    backbone_lr: float | None = None,
    freeze_backbone: bool = False,
    extra_params: Sequence[torch.nn.Parameter] | None = None,
) -> tuple[list[dict], list[torch.nn.Parameter], list[tuple[torch.nn.Parameter, bool]]]:
    """Build optimizer param groups with optional backbone freeze or differential LR."""
    head_param_ids = {id(p) for p in model.head.parameters()}
    saved_requires_grad: list[tuple[torch.nn.Parameter, bool]] = []
    extras = list(extra_params) if extra_params else []

    if freeze_backbone:
        for p in model.parameters():
            if id(p) not in head_param_ids:
                saved_requires_grad.append((p, p.requires_grad))
                p.requires_grad_(False)
        head_params = list(model.head.parameters()) + extras
        param_groups = [{"params": head_params, "lr": lr, "_peak_lr": lr}]
        return param_groups, head_params, saved_requires_grad

    if backbone_lr is not None:
        backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
        head_params = list(model.head.parameters()) + extras
        param_groups = [
            {"params": backbone_params, "lr": backbone_lr, "_peak_lr": backbone_lr},
            {"params": head_params, "lr": lr, "_peak_lr": lr},
        ]
        return param_groups, backbone_params + head_params, saved_requires_grad

    all_params = list(model.parameters()) + extras
    param_groups = [{"params": all_params, "lr": lr, "_peak_lr": lr}]
    return param_groups, all_params, saved_requires_grad


def set_param_group_lrs(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.10,
) -> float:
    """Update optimizer param group LRs with cosine warmup/decay and return base LR."""
    lr = cosine_lr(
        step,
        total_steps,
        base_lr,
        warmup_frac=warmup_frac,
        min_lr_frac=min_lr_frac,
    )
    for group in optimizer.param_groups:
        peak_lr = float(group.get("_peak_lr", base_lr))
        group["lr"] = (
            lr
            if peak_lr == base_lr
            else cosine_lr(
                step,
                total_steps,
                peak_lr,
                warmup_frac=warmup_frac,
                min_lr_frac=min_lr_frac,
            )
        )
    return lr


def eval_subset_indices(
    n_samples: int, max_samples: int | None
) -> torch.Tensor | None:
    """Return deterministic subset indices for eval, None for full set, or empty tensor to skip."""
    if max_samples is None or max_samples >= n_samples:
        return None
    if max_samples <= 0:
        return torch.empty((0,), dtype=torch.long)
    return torch.linspace(0, n_samples - 1, steps=max_samples).long()


def train_steps(
    model: RecogniserV2,
    samples_x: torch.Tensor,
    samples_y: torch.Tensor,
    cfg: TrainConfig | None = None,
    sample_pool: torch.Tensor | None = None,
    hard_pairs: Sequence[tuple[int, int]] | None = None,
    hard_pair_weight: float = 0.0,
    hard_pair_margin: float = 2.0,
    eval_train_max_samples: int | None = None,
) -> dict:
    """Deterministic PyTorch training loop with AdamW, cosine LR, and CosFace ramp."""
    cfg = cfg or TrainConfig()
    if cfg.num_threads is not None:
        torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    device = samples_x.device
    n_samples = samples_x.shape[0]
    batch_size = min(cfg.batch_size, n_samples)

    use_jepa = cfg.jepa_lambda > 0.0
    predictor: torch.nn.Linear | None = None
    if use_jepa and cfg.jepa_predictor:
        embed_dim = int(model.head.weight.shape[1])
        predictor = torch.nn.Linear(embed_dim, embed_dim, bias=False).to(device)
        with torch.no_grad():
            torch.nn.init.eye_(predictor.weight)

    extra_params = list(predictor.parameters()) if predictor is not None else None
    param_groups, trainable_params, saved_requires_grad = build_param_groups(
        model,
        lr=cfg.lr,
        backbone_lr=cfg.backbone_lr,
        freeze_backbone=cfg.freeze_backbone,
        extra_params=extra_params,
    )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
    )

    n_classes = int(model.head.weight.shape[0])
    pair_lookup = (
        build_hard_pair_lookup(n_classes, hard_pairs, device)
        if hard_pair_weight > 0.0 and hard_pairs
        else None
    )

    model.train()
    if predictor is not None:
        predictor.train()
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
    ema_jepa: float | None = None
    class_to_indices: dict[int, list[int]] = {}
    if use_jepa and cfg.jepa_cross_view:
        for sample_idx, label in enumerate(samples_y.detach().cpu().tolist()):
            class_to_indices.setdefault(int(label), []).append(sample_idx)

    jepa_every = max(1, int(cfg.jepa_every))
    jepa_start = int(0.15 * cfg.total_steps)
    jepa_ramp_steps = max(1, int(0.15 * cfg.total_steps))
    telemetry_every = max(1, int(cfg.telemetry_every))

    try:
        for step in range(cfg.total_steps):
            if not use_jepa or step < jepa_start:
                jepa_scale = 0.0
            else:
                jepa_scale = min(1.0, (step - jepa_start + 1) / jepa_ramp_steps)
            run_jepa_step = (
                use_jepa
                and jepa_scale > 0.0
                and (step % jepa_every == 0 or step == cfg.total_steps - 1)
            )
            if batch_size == n_samples:
                idx_cpu: list[int] | None = list(range(n_samples)) if run_jepa_step else None
                bx, by = samples_x, samples_y
            else:
                if sample_pool is not None:
                    pool_idx = torch.randint(0, sample_pool.shape[0], (batch_size,), generator=gen)
                    idx_t = sample_pool[pool_idx.to(sample_pool.device)]
                else:
                    idx_t = torch.randint(0, n_samples, (batch_size,), generator=gen)
                idx_cpu = idx_t.tolist() if run_jepa_step else None
                idx = idx_t.to(device)
                bx, by = samples_x[idx], samples_y[idx]

            lr = set_param_group_lrs(
                optimizer,
                step,
                cfg.total_steps,
                cfg.lr,
                warmup_frac=cfg.warmup_frac,
                min_lr_frac=cfg.min_lr_frac,
            )

            margin = cosface_margin(
                step,
                cfg.total_steps,
                margin_start=cfg.margin_start,
                margin_end=cfg.margin_end,
                ramp_frac=cfg.margin_ramp_frac,
                delay_frac=cfg.margin_delay_frac,
            )

            optimizer.zero_grad(set_to_none=True)
            logits, emb = model(bx, targets=by, margin=margin)
            ce_loss = F.cross_entropy(logits, by)
            if run_jepa_step:
                k = max(1, min(batch_size, int(round(batch_size * cfg.jepa_batch_frac))))
                bx_j = bx[:k]
                by_j = by[:k]
                emb_j = emb[:k]
                if cfg.jepa_cross_view:
                    assert idx_cpu is not None
                    by_cpu = by_j.detach().cpu().tolist()
                    target_indices: list[int] = []
                    for src_idx, cls_id in zip(idx_cpu[:k], by_cpu):
                        pool = class_to_indices[int(cls_id)]
                        if len(pool) <= 1:
                            target_indices.append(src_idx)
                        else:
                            r = int(torch.randint(0, len(pool), (1,), generator=gen).item())
                            if pool[r] == src_idx:
                                r = (r + 1) % len(pool)
                            target_indices.append(pool[r])
                    bx_target = samples_x[
                        torch.tensor(target_indices, dtype=torch.long, device=device)
                    ]
                else:
                    bx_target = bx_j
                z_pred = (
                    model.encode_masked(bx_j, cfg.jepa_mask_ratio, generator=gen)
                    if cfg.jepa_mask_ratio > 0.0
                    else emb_j
                )
                if predictor is not None:
                    z_pred = F.normalize(predictor(z_pred), dim=-1)
                with torch.no_grad():
                    z_target = model.encode(bx_target)
                jepa_loss = (1.0 - (z_pred * z_target).sum(dim=-1)).mean()
                var_loss = F.relu(0.08 - emb.std(dim=0, unbiased=False)).mean()
                loss = (
                    ce_loss
                    + (cfg.jepa_lambda * jepa_scale) * jepa_loss
                    + 15.0 * var_loss
                )
                step_jepa_loss = float(jepa_loss.item())
                ema_jepa = (
                    step_jepa_loss
                    if ema_jepa is None
                    else 0.9 * ema_jepa + 0.1 * step_jepa_loss
                )
            else:
                loss = ce_loss
                step_jepa_loss = 0.0
            if hard_pair_weight > 0.0 and pair_lookup is not None:
                pair_loss = compute_hard_pair_loss(
                    logits, by, pair_lookup, margin=hard_pair_margin
                )
                if pair_loss is not None:
                    loss = loss + hard_pair_weight * pair_loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at step {step}: {float(loss.item())}"
                )
            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, cfg.grad_clip, error_if_nonfinite=True
                ).item()
            )
            optimizer.step()

            step_loss = float(loss.item())
            step_acc = float((logits.detach().argmax(dim=-1) == by).float().mean().item())
            ema_loss = step_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * step_loss
            ema_acc = step_acc if ema_acc is None else 0.95 * ema_acc + 0.05 * step_acc
            if step == 0:
                initial_loss = step_loss
            last_step_loss = step_loss
            is_log_step = cfg.log_every > 0 and (
                (step + 1) % cfg.log_every == 0 or (step + 1) == cfg.total_steps
            )
            if (
                step % telemetry_every == 0
                or is_log_step
                or step == cfg.total_steps - 1
            ):
                last_telemetry = compute_telemetry(model, emb, grad_norm)
            history.append(
                {
                    "step": float(step),
                    "loss": step_loss,
                    "jepa_loss": step_jepa_loss,
                    "lr": lr,
                    "margin": margin,
                    **last_telemetry,
                }
            )
            if is_log_step:
                done = step + 1
                elapsed = max(time.perf_counter() - t0, 1e-6)
                sps = (done * batch_size) / elapsed
                rem_sec = (elapsed / done) * (cfg.total_steps - done)
                ep = (done * batch_size) / max(n_samples, 1)

                prefix = cfg.log_prefix or "train"
                jepa_display = ema_jepa if ema_jepa is not None else step_jepa_loss
                jepa_part = f" | jepa {jepa_display:.4f}" if use_jepa else ""
                z_part = (
                    f" | z {last_telemetry['t2_zero_rate'] * 100:.1f}%"
                    if model.cfg.ternary
                    else ""
                )
                print(
                    f"[{prefix}] step {done}/{cfg.total_steps} (ep {ep:.2f}) | "
                    f"loss {step_loss:.4f} (ema {ema_loss:.4f}){jepa_part} | "
                    f"acc {ema_acc * 100:.1f}% | lr {lr:.2e} | m {margin:.3f} | "
                    f"std {last_telemetry['emb_std']:.4f} | gn {grad_norm:.2f}{z_part} | "
                    f"{sps:.0f} smp/s | elap {format_duration(elapsed)} | eta {format_duration(rem_sec)}",
                    flush=True,
                )
    finally:
        for p, orig_req_grad in saved_requires_grad:
            p.requires_grad_(orig_req_grad)

    model.eval()
    eval_idx = eval_subset_indices(n_samples, eval_train_max_samples)
    if eval_idx is not None and eval_idx.numel() == 0:
        final_loss = last_step_loss
        final_acc = 0.0
    else:
        if eval_idx is not None:
            idx_dev = eval_idx.to(device)
            x_eval = samples_x[idx_dev]
            y_eval = samples_y[idx_dev]
        else:
            x_eval = samples_x
            y_eval = samples_y
        n_eval = int(x_eval.shape[0])
        eval_bs = 256
        total_loss = 0.0
        total_correct = 0
        with torch.no_grad():
            for start in range(0, n_eval, eval_bs):
                end = min(start + eval_bs, n_eval)
                bx = x_eval[start:end]
                by = y_eval[start:end]
                logits, _ = model(bx)
                total_loss += float(F.cross_entropy(logits, by, reduction="sum").item())
                total_correct += int((logits.argmax(dim=-1) == by).sum().item())
        final_loss = total_loss / max(n_eval, 1)
        final_acc = total_correct / max(n_eval, 1)

    return {
        "initial_loss": initial_loss,
        "last_step_loss": last_step_loss,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "telemetry": last_telemetry,
        "history": history,
    }
