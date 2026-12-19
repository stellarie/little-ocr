"""Evaluation metrics for little-det text detector."""
from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .targets import DetSample


def _count_connected_components(binary_mask: np.ndarray) -> int:
    """Count 8-connected foreground components in a 2D boolean mask."""
    mask = np.asarray(binary_mask, dtype=bool)
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    count = 0

    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        count += 1
        visited[y0, x0] = True
        queue: deque[tuple[int, int]] = deque([(y0, x0)])
        while queue:
            cy, cx = queue.popleft()
            y_lo = max(0, cy - 1)
            y_hi = min(h, cy + 2)
            x_lo = max(0, cx - 1)
            x_hi = min(w, cx + 2)
            for ny in range(y_lo, y_hi):
                for nx in range(x_lo, x_hi):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
    return count


def _binary_dice(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    inter = float(np.logical_and(pred_bin, gt_bin).sum())
    denom = float(pred_bin.sum() + gt_bin.sum())
    return (2.0 * inter + eps) / (denom + eps)


@torch.no_grad()
def evaluate_detector(
    model: nn.Module,
    samples: Sequence[DetSample],
    device: str | torch.device = "cpu",
    mask_thresh: float = 0.5,
    kernel_thresh: float = 0.5,
) -> dict[str, float]:
    """Evaluate a LittleDet model on a sequence of DetSample instances."""
    if not samples:
        return {
            "text_mask_dice": 0.0,
            "line_kernel_dice": 0.0,
            "orient_mae_deg": 0.0,
            "hard_neg_fp_rate": 0.0,
            "line_count_mae": 0.0,
        }

    was_training = model.training
    model.eval()
    dev = torch.device(device)

    mask_dices: list[float] = []
    kernel_dices: list[float] = []
    orient_errs_deg: list[np.ndarray] = []
    hard_neg_fps: list[float] = []
    line_count_errs: list[float] = []

    for sample in samples:
        img = (
            torch.from_numpy(sample.image)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=dev, dtype=torch.float32)
            / 255.0
        )
        pred = model(img)[0]

        pred_mask_bin = (torch.sigmoid(pred[0]) > mask_thresh).cpu().numpy()
        gt_mask_bin = sample.text_mask > 0.5
        mask_dices.append(_binary_dice(pred_mask_bin, gt_mask_bin))

        pred_kernel_bin = (torch.sigmoid(pred[1]) > kernel_thresh).cpu().numpy()
        gt_kernel_bin = sample.line_kernel > 0.5
        kernel_dices.append(_binary_dice(pred_kernel_bin, gt_kernel_bin))

        orient_valid = sample.orient_mask > 0.5
        if np.any(orient_valid):
            u = pred[2].cpu().numpy()
            v = pred[3].cpu().numpy()
            pred_ang = 0.5 * np.arctan2(v[orient_valid], u[orient_valid])
            gt_ang = 0.5 * np.arctan2(
                sample.sin_2theta[orient_valid], sample.cos_2theta[orient_valid]
            )
            diff_deg = np.abs(np.degrees(pred_ang - gt_ang)) % 180.0
            diff_deg = np.minimum(diff_deg, 180.0 - diff_deg)
            orient_errs_deg.append(diff_deg)

        if len(sample.lines) == 0:
            hard_neg_fps.append(float(pred_mask_bin.mean()))

        pred_lines = _count_connected_components(pred_kernel_bin)
        line_count_errs.append(float(abs(pred_lines - len(sample.lines))))

    if was_training:
        model.train()

    orient_mae = (
        float(np.concatenate(orient_errs_deg).mean()) if orient_errs_deg else 0.0
    )
    hard_neg_fp = float(np.mean(hard_neg_fps)) if hard_neg_fps else 0.0

    return {
        "text_mask_dice": float(np.mean(mask_dices)),
        "line_kernel_dice": float(np.mean(kernel_dices)),
        "orient_mae_deg": orient_mae,
        "hard_neg_fp_rate": hard_neg_fp,
        "line_count_mae": float(np.mean(line_count_errs)),
    }
