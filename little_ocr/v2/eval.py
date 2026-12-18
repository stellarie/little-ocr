"""Evaluation arms and promotion gates for little-ocr v2."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import RecogniserV2
from .quant import q8_prototype_logits, quantize_prototypes_q8


@dataclass(frozen=True)
class PromotionGates:
    min_memorise_acc: float = 0.99
    min_50class_fp32_acc: float = 0.45
    min_800class_fp32_acc: float = 0.0818
    max_t2_drop: float = 0.02
    max_q8_drop: float = 0.005


@torch.no_grad()
def evaluate_arms(
    model_fp32: RecogniserV2,
    model_t2: RecogniserV2,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate Arm A (fp32), Arm B (t2 + fp32 proto), and Arm C (t2 + q8 proto)."""
    model_fp32.eval()
    model_t2.eval()

    n_samples = int(x_val.shape[0])
    w_norm = F.normalize(model_t2.head.weight.detach(), dim=-1)
    q_weight, scales = quantize_prototypes_q8(w_norm)

    correct_a = 0
    correct_b = 0
    correct_c = 0
    loss_a = 0.0
    loss_b = 0.0
    loss_c = 0.0
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        bx = x_val[start:end]
        by = y_val[start:end]

        logits_a, _ = model_fp32(bx)
        correct_a += int((logits_a.argmax(dim=-1) == by).sum().item())
        loss_a += float(F.cross_entropy(logits_a, by, reduction="sum").item())

        logits_b, emb_b = model_t2(bx)
        correct_b += int((logits_b.argmax(dim=-1) == by).sum().item())
        loss_b += float(F.cross_entropy(logits_b, by, reduction="sum").item())

        logits_c = q8_prototype_logits(emb_b, q_weight, scales, scale=model_t2.head.scale)
        correct_c += int((logits_c.argmax(dim=-1) == by).sum().item())
        loss_c += float(F.cross_entropy(logits_c, by, reduction="sum").item())

    denom = max(n_samples, 1)
    fp32_acc = correct_a / denom
    t2_acc = correct_b / denom
    q8_acc = correct_c / denom

    return {
        "fp32_acc": fp32_acc,
        "t2_acc": t2_acc,
        "q8_acc": q8_acc,
        "t2_drop": fp32_acc - t2_acc,
        "q8_drop": t2_acc - q8_acc,
        "fp32_loss": loss_a / denom,
        "t2_loss": loss_b / denom,
        "q8_loss": loss_c / denom,
    }


def check_promotion(
    stage: str,
    metrics: dict[str, float],
    gates: PromotionGates = PromotionGates(),
) -> tuple[bool, list[str]]:
    """Enforce both absolute accuracy floors and relative t2/q8 drop limits."""
    reasons: list[str] = []
    stage_key = stage.strip().lower()

    if stage_key in ("memorise", "memorize", "stage0"):
        acc = metrics.get("fp32_acc", metrics.get("acc"))
        if acc is None:
            reasons.append("missing fp32_acc for memorise stage")
        elif acc < gates.min_memorise_acc:
            reasons.append(
                f"memorise acc {acc:.4f} < floor {gates.min_memorise_acc:.4f}"
            )
        return len(reasons) == 0, reasons

    if stage_key in ("50class", "stage1"):
        floor = gates.min_50class_fp32_acc
    elif stage_key in ("800class", "stage2"):
        floor = gates.min_800class_fp32_acc
    else:
        raise ValueError(f"Unknown promotion stage: {stage!r}")

    fp32_acc = metrics.get("fp32_acc")
    if fp32_acc is None:
        reasons.append(f"missing fp32_acc for stage {stage!r}")
    elif fp32_acc < floor:
        reasons.append(f"fp32_acc {fp32_acc:.4f} < floor {floor:.4f}")

    t2_drop = metrics.get("t2_drop")
    if t2_drop is None and fp32_acc is not None and "t2_acc" in metrics:
        t2_drop = fp32_acc - metrics["t2_acc"]
    if t2_drop is None:
        reasons.append(f"missing t2_drop/t2_acc for stage {stage!r}")
    elif t2_drop > gates.max_t2_drop:
        reasons.append(f"t2_drop {t2_drop:.4f} > limit {gates.max_t2_drop:.4f}")

    q8_drop = metrics.get("q8_drop")
    if q8_drop is None and "t2_acc" in metrics and "q8_acc" in metrics:
        q8_drop = metrics["t2_acc"] - metrics["q8_acc"]
    if q8_drop is not None and q8_drop > gates.max_q8_drop:
        reasons.append(f"q8_drop {q8_drop:.4f} > limit {gates.max_q8_drop:.4f}")

    return len(reasons) == 0, reasons
