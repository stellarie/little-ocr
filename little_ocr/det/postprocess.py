"""Zero-PyTorch post-processing for little-det 4-channel predictions."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .targets import decode_orientation


@dataclass
class DetectedLineRegion:
    """Single detected text line region in input image coordinates."""

    bbox_xyxy: tuple[int, int, int, int]
    center_xy: tuple[float, float]
    angle_rad: float
    angle_deg: float
    is_vertical: bool
    deskew_deg: float
    score: float
    area_px: int


def _sigmoid(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))


def _connected_components_4(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4-connected components in a 2D boolean array (1..num_labels)."""
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.nonzero(binary)
    next_label = 0
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if labels[start_y, start_x] != 0:
            continue
        next_label += 1
        labels[start_y, start_x] = next_label
        queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
        while queue:
            cy, cx = queue.popleft()
            if cy > 0 and binary[cy - 1, cx] and labels[cy - 1, cx] == 0:
                labels[cy - 1, cx] = next_label
                queue.append((cy - 1, cx))
            if cy + 1 < h and binary[cy + 1, cx] and labels[cy + 1, cx] == 0:
                labels[cy + 1, cx] = next_label
                queue.append((cy + 1, cx))
            if cx > 0 and binary[cy, cx - 1] and labels[cy, cx - 1] == 0:
                labels[cy, cx - 1] = next_label
                queue.append((cy, cx - 1))
            if cx + 1 < w and binary[cy, cx + 1] and labels[cy, cx + 1] == 0:
                labels[cy, cx + 1] = next_label
                queue.append((cy, cx + 1))
    return labels, next_label


def _estimate_kernel_thickness(ys: np.ndarray, xs: np.ndarray) -> float:
    """Estimate minor-axis thickness of a 2D pixel component via covariance eigenvalues."""
    if ys.size <= 1:
        return 1.0
    yf = ys.astype(np.float64)
    xf = xs.astype(np.float64)
    dy = yf - yf.mean()
    dx = xf - xf.mean()
    cxx = float(np.mean(dx * dx))
    cyy = float(np.mean(dy * dy))
    cxy = float(np.mean(dx * dy))
    disc = math.sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy))
    lam_min = max(0.0, 0.5 * ((cxx + cyy) - disc))
    # For a uniform strip of thickness T, minor-axis variance is T^2 / 12.
    return max(1.0, math.sqrt(12.0 * lam_min))


def _expand_labels_into_mask(
    seed_labels: np.ndarray,
    text_mask_bin: np.ndarray,
    max_dist_by_label: dict[int, int] | None = None,
    expand_scale: float = 1.8,
) -> np.ndarray:
    """Bounded multi-source 4-connected BFS expanding kernel labels into text_mask_bin.

    Each kernel component is capped to at most ``max_dist`` BFS steps from its seed
    pixels, where ``max_dist = max(2, int(round(expand_scale * kernel_thickness)))``.
    This prevents unbounded flood-fill into noisy background regions (hair, UI borders).
    """
    h, w = seed_labels.shape
    expanded = seed_labels.copy()
    ys, xs = np.nonzero(seed_labels > 0)
    if ys.size == 0:
        return expanded

    if max_dist_by_label is None:
        max_dist_by_label = {}
        for lbl in np.unique(seed_labels[ys, xs]).tolist():
            lbl_int = int(lbl)
            sel = seed_labels[ys, xs] == lbl_int
            thickness = _estimate_kernel_thickness(ys[sel], xs[sel])
            max_dist_by_label[lbl_int] = max(2, int(round(expand_scale * thickness)))

    queue: deque[tuple[int, int, int, int]] = deque(
        (y, x, int(seed_labels[y, x]), 0) for y, x in zip(ys.tolist(), xs.tolist())
    )
    while queue:
        cy, cx, lbl, dist = queue.popleft()
        if dist >= max_dist_by_label.get(lbl, 2):
            continue
        ndist = dist + 1
        if cy > 0 and text_mask_bin[cy - 1, cx] and expanded[cy - 1, cx] == 0:
            expanded[cy - 1, cx] = lbl
            queue.append((cy - 1, cx, lbl, ndist))
        if cy + 1 < h and text_mask_bin[cy + 1, cx] and expanded[cy + 1, cx] == 0:
            expanded[cy + 1, cx] = lbl
            queue.append((cy + 1, cx, lbl, ndist))
        if cx > 0 and text_mask_bin[cy, cx - 1] and expanded[cy, cx - 1] == 0:
            expanded[cy, cx - 1] = lbl
            queue.append((cy, cx - 1, lbl, ndist))
        if cx + 1 < w and text_mask_bin[cy, cx + 1] and expanded[cy, cx + 1] == 0:
            expanded[cy, cx + 1] = lbl
            queue.append((cy, cx + 1, lbl, ndist))
    return expanded


def _compute_deskew_deg(angle_deg: float, is_vertical: bool) -> float:
    """Compute deskew rotation angle in degrees to align a line to 0° (H) or 90° (V)."""
    if not is_vertical:
        return -float(angle_deg)
    # Wrap (90 - angle_deg) into [-90, 90); for vertical lines (|angle_deg| >= 45) this lies in [-45, 45].
    wrapped = ((90.0 - float(angle_deg) + 90.0) % 180.0) - 90.0
    if wrapped == -90.0:
        wrapped = 0.0
    return wrapped


def extract_lines(
    pred_4ch: np.ndarray,
    out_stride: int = 2,
    kernel_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    min_area: int = 4,
    min_box_side: int = 2,
    max_aspect_ratio: float = 40.0,
    expand_scale: float = 1.8,
) -> list[DetectedLineRegion]:
    """Extract oriented text line regions from 4-channel detector logits.

    Args:
        pred_4ch: Float array of shape ``[4, H, W]`` (or ``[1, 4, H, W]``) with channels
            ``[text_mask_logit, line_kernel_logit, cos_2theta, sin_2theta]``.
        out_stride: Spatial stride of the prediction map relative to the input image.
        kernel_thresh: Probability threshold on sigmoid(line_kernel).
        mask_thresh: Probability threshold on sigmoid(text_mask) for bbox expansion.
        min_area: Minimum kernel component area (in feature-map pixels).
        min_box_side: Minimum bounding-box width or height in input image pixels.
        max_aspect_ratio: Maximum allowed ``max(bw, bh) / min(bw, bh)`` ratio.
        expand_scale: Max BFS expansion distance as a multiple of kernel thickness.
    """
    arr = np.asarray(pred_4ch, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[0] != 4:
        raise ValueError(f"Expected pred_4ch of shape [4, H, W], got {arr.shape}")

    text_prob = _sigmoid(arr[0])
    kernel_prob = _sigmoid(arr[1])
    cos_map = arr[2]
    sin_map = arr[3]

    kernel_bin = kernel_prob > kernel_thresh
    mask_bin = text_prob > mask_thresh

    raw_labels, num_labels = _connected_components_4(kernel_bin)
    if num_labels == 0:
        return []

    # Filter small kernel components before expanding into text_mask.
    valid_labels = np.zeros_like(raw_labels)
    valid_ids: list[int] = []
    for lbl in range(1, num_labels + 1):
        comp_mask = raw_labels == lbl
        if int(comp_mask.sum()) >= min_area:
            valid_labels[comp_mask] = lbl
            valid_ids.append(lbl)

    if not valid_ids:
        return []

    expanded_labels = _expand_labels_into_mask(
        valid_labels, mask_bin, expand_scale=expand_scale
    )
    stride = int(out_stride)
    min_area_px = max(1, int(min_area)) * stride * stride
    regions: list[DetectedLineRegion] = []

    for lbl in valid_ids:
        k_ys, k_xs = np.nonzero(valid_labels == lbl)
        weights = kernel_prob[k_ys, k_xs]
        w_sum = float(weights.sum())
        if w_sum <= 0.0:
            cos_pool = float(cos_map[k_ys, k_xs].mean())
            sin_pool = float(sin_map[k_ys, k_xs].mean())
        else:
            cos_pool = float((cos_map[k_ys, k_xs] * weights).sum() / w_sum)
            sin_pool = float((sin_map[k_ys, k_xs] * weights).sum() / w_sum)

        angle_rad, is_vertical = decode_orientation(cos_pool, sin_pool)
        angle_deg = math.degrees(angle_rad)
        deskew_deg = _compute_deskew_deg(angle_deg, is_vertical)

        e_ys, e_xs = np.nonzero(expanded_labels == lbl)
        x0 = int(e_xs.min()) * stride
        y0 = int(e_ys.min()) * stride
        x1 = (int(e_xs.max()) + 1) * stride
        y1 = (int(e_ys.max()) + 1) * stride

        bw = x1 - x0
        bh = y1 - y0
        min_side = min(bw, bh)
        max_side = max(bw, bh)
        area_px = int(e_ys.size) * stride * stride
        if (
            min_side < min_box_side
            or area_px < min_area_px
            or (max_side / max(min_side, 1)) > max_aspect_ratio
        ):
            continue

        center_xy = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        score = float(weights.mean())

        regions.append(
            DetectedLineRegion(
                bbox_xyxy=(x0, y0, x1, y1),
                center_xy=center_xy,
                angle_rad=angle_rad,
                angle_deg=angle_deg,
                is_vertical=is_vertical,
                deskew_deg=deskew_deg,
                score=score,
                area_px=area_px,
            )
        )

    # Reading order: right-to-left then top-to-bottom for predominantly vertical pages,
    # otherwise top-to-bottom then left-to-right.
    n_vertical = sum(1 for r in regions if r.is_vertical)
    if n_vertical > len(regions) / 2:
        regions.sort(key=lambda r: (-r.center_xy[0], r.center_xy[1]))
    else:
        regions.sort(key=lambda r: (r.center_xy[1], r.center_xy[0]))

    return regions
