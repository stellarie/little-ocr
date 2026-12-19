from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class DetSample:
    """Single synthetic detection sample with pixel-aligned ground-truth targets."""

    image: np.ndarray
    text_mask: np.ndarray
    line_kernel: np.ndarray
    cos_2theta: np.ndarray
    sin_2theta: np.ndarray
    orient_mask: np.ndarray
    lines: list[dict[str, Any]] = field(default_factory=list)


def encode_orientation(angle_rad: float) -> tuple[float, float]:
    """Encode line orientation modulo pi as (cos(2*theta), sin(2*theta))."""
    two_theta = 2.0 * float(angle_rad)
    return (math.cos(two_theta), math.sin(two_theta))


def decode_orientation(cos_2t: float, sin_2t: float) -> tuple[float, bool]:
    """Decode (cos(2*theta), sin(2*theta)) to (angle_rad in [-pi/2, pi/2], is_vertical)."""
    angle_rad = 0.5 * math.atan2(float(sin_2t), float(cos_2t))
    is_vertical = float(cos_2t) < 0.0
    return (angle_rad, is_vertical)


def rasterize_line_kernel(
    h: int,
    w: int,
    center_xy: tuple[float, float],
    length: float,
    thickness: float,
    angle_rad: float,
    shrink_thickness: float = 0.45,
    shrink_length: float = 0.92,
) -> np.ndarray:
    """Rasterize a shrunk rotated rectangle as a binary float32 mask of shape [h, w]."""
    if h <= 0 or w <= 0 or length <= 0.0 or thickness <= 0.0:
        return np.zeros((max(0, h), max(0, w)), dtype=np.float32)

    half_l = max(0.5, 0.5 * float(length) * float(shrink_length))
    half_t = max(0.5, 0.5 * float(thickness) * float(shrink_thickness))

    cx, cy = float(center_xy[0]), float(center_xy[1])
    ux, uy = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    vx, vy = -uy, ux

    corners = [
        (cx - half_l * ux - half_t * vx, cy - half_l * uy - half_t * vy),
        (cx + half_l * ux - half_t * vx, cy + half_l * uy - half_t * vy),
        (cx + half_l * ux + half_t * vx, cy + half_l * uy + half_t * vy),
        (cx - half_l * ux + half_t * vx, cy - half_l * uy + half_t * vy),
    ]

    canvas = Image.new("L", (int(w), int(h)), color=0)
    draw = ImageDraw.Draw(canvas)
    draw.polygon(corners, fill=1)
    arr = np.asarray(canvas, dtype=np.uint8)
    return (arr > 0).astype(np.float32)
