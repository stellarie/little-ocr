from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

VERTICAL_PUNCT_MAP: dict[str, str] = {
    "ー": "丨",
    "（": "︵",
    "）": "︶",
    "「": "﹁",
    "」": "﹂",
    "『": "﹃",
    "』": "﹄",
    "【": "︻",
    "】": "︼",
    "〈": "︿",
    "〉": "﹀",
    "《": "︽",
    "》": "︾",
    "…": "⋮",
    "—": "︱",
    "〜": "︴",
}

_FONT_EXTENSIONS: tuple[str, ...] = (".ttf", ".otf", ".ttc")


@dataclass
class AugmentConfig:
    """Independent glyph augmentation parameters (decouples polarity from stroke ops)."""

    invert_p: float = 0.5
    stroke_ops: tuple[str, ...] = ("erode", "none", "dilate")
    max_rotation_deg: float = 8.0
    blur_p: float = 0.25
    noise_std: float = 6.0
    outline_p: float = 0.15
    vertical_punct_map: dict[str, str] = field(
        default_factory=lambda: dict(VERTICAL_PUNCT_MAP)
    )


def map_vertical_punct(char: str, mapping: dict[str, str] | None = None) -> str:
    """Substitute UAX #50 vertical punctuation variants when rendering vertical text."""
    table = VERTICAL_PUNCT_MAP if mapping is None else mapping
    return table.get(char, char)


def _load_font(
    font_path: str | Path | None, pixel_size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        path = Path(font_path)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=pixel_size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=pixel_size)
    except TypeError:
        return ImageFont.load_default()


def _fit_glyph_square(img: Image.Image, target_size: int, margin_ratio: float = 0.1) -> Image.Image:
    """Crop tight glyph ink and pad to a square canvas preserving aspect ratio."""
    bbox = img.getbbox()
    if bbox is None:
        return Image.new("L", (target_size, target_size), color=0)

    cropped = img.crop(bbox)
    w, h = cropped.size
    inner = max(1, int(round(target_size * (1.0 - 2.0 * margin_ratio))))
    scale = inner / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (target_size, target_size), color=0)
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def render_glyph(
    char: str,
    font_path: str | Path | None,
    size: int = 32,
    cfg: AugmentConfig | None = None,
    rng: np.random.Generator | None = None,
    vertical: bool = False,
) -> np.ndarray:
    """Render a single glyph to a (size, size) uint8 array with independent augmentations."""
    if cfg is None:
        cfg = AugmentConfig()
    if rng is None:
        rng = np.random.default_rng()

    glyph_char = map_vertical_punct(char, cfg.vertical_punct_map) if vertical else char
    hi_res = max(64, size * 2)
    font = _load_font(font_path, int(hi_res * 0.78))

    # Render white ink (255) on black background (0) so morphology is polarity-invariant.
    raw = Image.new("L", (hi_res * 2, hi_res * 2), color=0)
    draw = ImageDraw.Draw(raw)
    draw.text((hi_res, hi_res), glyph_char, fill=255, font=font, anchor="mm")
    canvas = _fit_glyph_square(raw, hi_res)

    # 1. Stroke width op (sampled independently of polarity).
    if cfg.stroke_ops:
        op_idx = int(rng.integers(0, len(cfg.stroke_ops)))
        stroke_op = cfg.stroke_ops[op_idx]
        if stroke_op == "dilate":
            canvas = canvas.filter(ImageFilter.MaxFilter(3))
        elif stroke_op == "erode":
            canvas = canvas.filter(ImageFilter.MinFilter(3))

    # 2. Optional outline effect.
    if cfg.outline_p > 0.0 and float(rng.random()) < cfg.outline_p:
        dilated = canvas.filter(ImageFilter.MaxFilter(3))
        eroded = canvas.filter(ImageFilter.MinFilter(3))
        canvas = ImageChops.difference(dilated, eroded)

    # 3. Small upright rotation only (never blind 90-degree rotation).
    if cfg.max_rotation_deg > 0.0:
        angle = float(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg))
        canvas = canvas.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=0,
        )

    # 4. Optional Gaussian blur.
    if cfg.blur_p > 0.0 and float(rng.random()) < cfg.blur_p:
        radius = float(rng.uniform(0.4, 1.0))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=radius))

    # 5. Downsample to target size.
    downsampled = canvas.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(downsampled, dtype=np.float32)

    # 6. Polarity inversion (sampled independently of stroke_op).
    if cfg.invert_p > 0.0 and float(rng.random()) < cfg.invert_p:
        arr = 255.0 - arr

    # 7. Additive Gaussian noise.
    if cfg.noise_std > 0.0:
        arr = arr + rng.normal(0.0, cfg.noise_std, size=arr.shape).astype(np.float32)

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _scan_font_dir(directory: Path) -> list[str]:
    found: list[str] = []
    if not directory.is_dir():
        return found
    for root, _, files in os.walk(directory):
        for name in files:
            if name.lower().endswith(_FONT_EXTENSIONS):
                found.append(str(Path(root) / name))
    return found


def discover_cjk_fonts(font_dirs: list[str | Path] | None = None) -> list[str]:
    """Discover valid .ttf/.otf/.ttc font paths across Windows, Linux, and macOS."""
    paths: set[str] = set()

    if font_dirs is not None:
        for d in font_dirs:
            paths.update(_scan_font_dir(Path(d)))
        return sorted(paths)

    if sys.platform == "win32":
        candidates = [Path(r"C:\Windows\Fonts")]
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
        for d in candidates:
            paths.update(_scan_font_dir(d))
        return sorted(paths)

    # Linux / macOS: prefer fc-list when available, then fall back to standard dirs.
    try:
        proc = subprocess.run(
            ["fc-list", ":", "file"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                raw_path = line.split(":", 1)[0].strip()
                if raw_path and raw_path.lower().endswith(_FONT_EXTENSIONS):
                    if Path(raw_path).is_file():
                        paths.add(raw_path)
    except (OSError, subprocess.SubprocessError):
        pass

    if not paths:
        for d in (
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
        ):
            paths.update(_scan_font_dir(d))

    return sorted(paths)
