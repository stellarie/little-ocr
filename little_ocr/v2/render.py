from __future__ import annotations

from dataclasses import dataclass, field
import io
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

DEFAULT_VN_PROFILE_PROBS: dict[str, float] = {
    "clean_bow": 0.35,
    "clean_wob": 0.15,
    "mild_bow": 0.15,
    "mild_wob": 0.10,
    "vn_composite": 0.25,
}


@dataclass
class AugmentConfig:
    """Glyph augmentation parameters with em-relative framing and 5-profile VN composite."""

    invert_p: float = 0.5
    stroke_ops: tuple[str, ...] = ("erode", "none", "dilate")
    max_rotation_deg: float = 8.0
    blur_p: float = 0.25
    noise_std: float = 6.0
    outline_p: float = 0.20
    lowres_p: float = 0.25
    lowres_min_px: int = 14
    lowres_max_px: int = 18
    jpeg_p: float = 0.20
    jpeg_quality_range: tuple[int, int] = (45, 85)
    em_framing: bool = True
    jitter_px: float = 1.0
    vn_profile_probs: dict[str, float] | None = field(
        default_factory=lambda: dict(DEFAULT_VN_PROFILE_PROBS)
    )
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


def _render_em_framed(
    char: str,
    glyph_char: str,
    font_path: str | Path | None,
    size: int,
    jitter_px: float,
    rng: np.random.Generator,
    vertical: bool,
) -> tuple[Image.Image, int]:
    """Render glyph at 4x resolution in an em-relative box (26x26 em + 3px margin at 32x32)."""
    scale = 4
    canvas_size = size * scale
    margin = int(round(canvas_size * (3.0 / 32.0)))
    em_px = max(1, canvas_size - 2 * margin)
    font = _load_font(font_path, em_px)

    jx = float(rng.uniform(-jitter_px * scale, jitter_px * scale)) if jitter_px > 0.0 else 0.0
    jy = float(rng.uniform(-jitter_px * scale, jitter_px * scale)) if jitter_px > 0.0 else 0.0

    canvas = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(canvas)

    if isinstance(font, ImageFont.FreeTypeFont):
        ascent, descent = font.getmetrics()
        line_h = max(1, ascent + descent)
        baseline_y = margin + (em_px - line_h) / 2.0 + ascent + jy
        advance = float(font.getlength(glyph_char))
        if advance <= 0.0:
            advance = float(em_px)
        x = (canvas_size - advance) / 2.0 + jx
        draw.text((x, baseline_y), glyph_char, fill=255, font=font, anchor="ls")
    else:
        draw.text(
            (canvas_size / 2.0 + jx, canvas_size / 2.0 + jy),
            glyph_char,
            fill=255,
            font=font,
            anchor="mm",
        )

    if vertical and char in ("。", "、"):
        bbox = canvas.getbbox()
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            cropped = canvas.crop(bbox)
            shifted = Image.new("L", (canvas_size, canvas_size), color=0)
            dst_x = max(0, min(canvas_size - (x1 - x0), canvas_size - x1))
            dst_y = max(0, min(canvas_size - (y1 - y0), canvas_size - y1))
            shifted.paste(cropped, (dst_x, dst_y))
            canvas = shifted

    return canvas, scale


def _sample_vn_profile(
    profile_probs: dict[str, float], rng: np.random.Generator
) -> str:
    names = list(profile_probs.keys())
    weights = np.asarray([max(0.0, float(profile_probs[k])) for k in names], dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0:
        return names[0]
    weights /= total
    idx = int(rng.choice(len(names), p=weights))
    return names[idx]


def _apply_mild_ops(
    canvas: Image.Image,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> Image.Image:
    # 1. Stroke width op (sampled independently of polarity).
    if cfg.stroke_ops:
        op_idx = int(rng.integers(0, len(cfg.stroke_ops)))
        stroke_op = cfg.stroke_ops[op_idx]
        if stroke_op == "dilate":
            canvas = canvas.filter(ImageFilter.MaxFilter(3))
        elif stroke_op == "erode":
            canvas = canvas.filter(ImageFilter.MinFilter(3))

    # 2. Small upright rotation only (never blind 90-degree rotation).
    if cfg.max_rotation_deg > 0.0:
        angle = float(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg))
        canvas = canvas.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=0,
        )

    # 3. Optional Gaussian blur.
    if cfg.blur_p > 0.0 and float(rng.random()) < cfg.blur_p:
        radius = float(rng.uniform(0.4, 1.0))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=radius))

    return canvas


def _composite_filled_outline(
    glyph_mask: Image.Image,
    size: int,
    scale: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Composite a filled bright glyph over a dilated dark outer stroke halo."""
    dilate_px = max(1, int(round(float(rng.uniform(0.75, 1.5)) * scale)))
    kernel_size = 2 * dilate_px + 1
    outline_mask = glyph_mask.filter(ImageFilter.MaxFilter(kernel_size))

    bg_lum = float(rng.uniform(65.0, 145.0))
    outline_lum = float(rng.uniform(0.0, 35.0))
    outline_alpha = float(rng.uniform(0.85, 1.0))
    fill_lum = float(rng.uniform(225.0, 255.0))

    outline_a = (np.asarray(outline_mask, dtype=np.float32) / 255.0) * outline_alpha
    glyph_a = np.asarray(glyph_mask, dtype=np.float32) / 255.0

    comp = np.full(glyph_a.shape, bg_lum, dtype=np.float32)
    comp = comp * (1.0 - outline_a) + outline_lum * outline_a
    comp = comp * (1.0 - glyph_a) + fill_lum * glyph_a

    comp_img = Image.fromarray(np.clip(np.rint(comp), 0, 255).astype(np.uint8), mode="L")
    downsampled = comp_img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(downsampled, dtype=np.float32)


_VN_BG_PATHS_CACHE: dict[str, list[Path]] = {}
_VN_BG_GRAY_CACHE: dict[str, np.ndarray] = {}
_VN_BG_GRAY_CACHE_MAX = 128


def _get_vn_backgrounds(bg_dir: Path | None = None) -> list[Path]:
    """Return a lazy-cached sorted list of real anime/VN background image paths."""
    target = (
        bg_dir
        if bg_dir is not None
        else Path(__file__).resolve().parents[2] / "runs" / "steam_vn_corpus" / "backgrounds"
    )
    key = str(target)
    if key not in _VN_BG_PATHS_CACHE:
        if target.is_dir():
            _VN_BG_PATHS_CACHE[key] = sorted(
                p
                for p in target.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
        else:
            _VN_BG_PATHS_CACHE[key] = []
    return _VN_BG_PATHS_CACHE[key]


def _load_vn_bg_crop(
    bg_paths: list[Path],
    h: int,
    w: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Load a random (h, w) grayscale crop from ``bg_paths``, or None on failure."""
    if not bg_paths:
        return None
    path = bg_paths[int(rng.integers(0, len(bg_paths)))]
    key = str(path)
    arr = _VN_BG_GRAY_CACHE.get(key)
    if arr is None:
        try:
            with Image.open(path) as img:
                arr = np.asarray(img.convert("L"), dtype=np.float32)
        except OSError:
            return None
        if len(_VN_BG_GRAY_CACHE) >= _VN_BG_GRAY_CACHE_MAX:
            _VN_BG_GRAY_CACHE.pop(next(iter(_VN_BG_GRAY_CACHE)))
        _VN_BG_GRAY_CACHE[key] = arr

    bh, bw = arr.shape[:2]
    if bh < h or bw < w:
        resized = Image.fromarray(arr.astype(np.uint8), mode="L").resize(
            (max(bw, w), max(bh, h)), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32)
        bh, bw = arr.shape[:2]

    y0 = int(rng.integers(0, bh - h + 1)) if bh > h else 0
    x0 = int(rng.integers(0, bw - w + 1)) if bw > w else 0
    return arr[y0 : y0 + h, x0 : x0 + w]


def _composite_vn(
    glyph_mask: Image.Image,
    size: int,
    scale: int,
    rng: np.random.Generator,
    bg_dir: Path | None = None,
) -> np.ndarray:
    """Composite light-on-dark VN dialog box glyph at 4x and downsample to (size, size)."""
    h, w = glyph_mask.size[1], glyph_mask.size[0]

    # 1. Translucent VN dialog-box overlay over a real anime/VN background crop (or synthetic gradient fallback).
    bg_paths = _get_vn_backgrounds(bg_dir)
    scene = _load_vn_bg_crop(bg_paths, h=h, w=w, rng=rng)
    if scene is None:
        scene_lum = float(rng.uniform(45.0, 140.0))
        grad_amp = float(rng.uniform(15.0, 45.0))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(1, w - 1)) - 0.5
        yy = (yy / max(1, h - 1)) - 0.5
        proj = xx * np.cos(theta) + yy * np.sin(theta)
        scene = np.clip(scene_lum + grad_amp * proj, 0.0, 255.0)
    box_lum = float(rng.uniform(12.0, 50.0))
    box_alpha = float(rng.uniform(0.55, 0.80))
    comp = scene * (1.0 - box_alpha) + box_lum * box_alpha

    # 2. Blurred Gaussian texture (sigma 3-9, blur 0.5-1.5 output px).
    tex_sigma = float(rng.uniform(3.0, 9.0))
    tex_blur = float(rng.uniform(0.5, 1.5)) * scale
    noise = rng.normal(0.0, tex_sigma, size=(h, w)).astype(np.float32)
    noise_img = Image.fromarray(np.clip(noise + 128.0, 0.0, 255.0).astype(np.uint8), mode="L")
    noise_blurred = np.asarray(
        noise_img.filter(ImageFilter.GaussianBlur(radius=tex_blur)), dtype=np.float32
    ) - 128.0
    comp = np.clip(comp + noise_blurred, 0.0, 255.0)

    # 3. Soft drop shadow: offset (+1..+2.5, +1..+2.5) output px, alpha 0.40-0.75, blur 0.6-1.4 output px.
    dx = int(round(float(rng.uniform(1.0, 2.5)) * scale))
    dy = int(round(float(rng.uniform(1.0, 2.5)) * scale))
    shadow_alpha = float(rng.uniform(0.40, 0.75))
    shadow_sigma = float(rng.uniform(0.6, 1.4)) * scale
    shadow_canvas = Image.new("L", (w, h), color=0)
    shadow_canvas.paste(glyph_mask, (dx, dy))
    shadow_canvas = shadow_canvas.filter(ImageFilter.GaussianBlur(radius=shadow_sigma))
    shadow_a = (np.asarray(shadow_canvas, dtype=np.float32) / 255.0) * shadow_alpha
    comp = comp * (1.0 - shadow_a)

    # 4. Dark external outline: dilation 0.75-1.5 output px, luminance 0-30, alpha 0.85-1.0.
    dilate_px = max(1, int(round(float(rng.uniform(0.75, 1.5)) * scale)))
    kernel_size = 2 * dilate_px + 1
    outline_mask = glyph_mask.filter(ImageFilter.MaxFilter(kernel_size))
    outline_lum = float(rng.uniform(0.0, 30.0))
    outline_alpha = float(rng.uniform(0.85, 1.0))
    outline_a = (np.asarray(outline_mask, dtype=np.float32) / 255.0) * outline_alpha
    comp = comp * (1.0 - outline_a) + outline_lum * outline_a

    # 5. Bright glyph fill: 70% white (235-255), 30% colored-luma (185-234).
    if float(rng.random()) < 0.70:
        fill_lum = float(rng.uniform(235.0, 255.0))
    else:
        fill_lum = float(rng.uniform(185.0, 234.0))
    glyph_a = np.asarray(glyph_mask, dtype=np.float32) / 255.0
    comp = comp * (1.0 - glyph_a) + fill_lum * glyph_a

    comp_img = Image.fromarray(np.clip(np.rint(comp), 0, 255).astype(np.uint8), mode="L")

    # 6. Optional final blur (25% prob, sigma 0.2-0.5 output px).
    if float(rng.random()) < 0.25:
        final_sigma = float(rng.uniform(0.2, 0.5)) * scale
        comp_img = comp_img.filter(ImageFilter.GaussianBlur(radius=final_sigma))

    downsampled = comp_img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(downsampled, dtype=np.uint8)


def _apply_post_degradations(
    arr: np.ndarray,
    size: int,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply optional 14-18 px low-res downscale/upscale and in-memory JPEG round-trip."""
    out = arr
    if cfg.lowres_p > 0.0 and float(rng.random()) < cfg.lowres_p:
        lo = max(1, min(int(cfg.lowres_min_px), int(cfg.lowres_max_px)))
        hi = max(lo, max(int(cfg.lowres_min_px), int(cfg.lowres_max_px)))
        small = int(rng.integers(lo, hi + 1))
        down_resample = (
            Image.Resampling.BOX if float(rng.random()) < 0.5 else Image.Resampling.BILINEAR
        )
        up_resample = (
            Image.Resampling.BICUBIC if float(rng.random()) < 0.5 else Image.Resampling.BILINEAR
        )
        img = Image.fromarray(out, mode="L")
        img = img.resize((small, small), down_resample).resize((size, size), up_resample)
        out = np.asarray(img, dtype=np.uint8)

    if cfg.jpeg_p > 0.0 and float(rng.random()) < cfg.jpeg_p:
        q_lo, q_hi = cfg.jpeg_quality_range
        q_min = max(1, min(int(q_lo), int(q_hi)))
        q_max = min(95, max(q_min, int(q_hi)))
        quality = int(rng.integers(q_min, q_max + 1))
        buf = io.BytesIO()
        Image.fromarray(out, mode="L").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = np.asarray(decoded.convert("L"), dtype=np.uint8)

    return out


def render_glyph(
    char: str,
    font_path: str | Path | None,
    size: int = 32,
    cfg: AugmentConfig | None = None,
    rng: np.random.Generator | None = None,
    vertical: bool = False,
) -> np.ndarray:
    """Render a single glyph to a (size, size) uint8 array with em-relative framing & augmentations."""
    if cfg is None:
        cfg = AugmentConfig()
    if rng is None:
        rng = np.random.default_rng()

    glyph_char = map_vertical_punct(char, cfg.vertical_punct_map) if vertical else char

    if cfg.em_framing:
        canvas, scale = _render_em_framed(
            char=char,
            glyph_char=glyph_char,
            font_path=font_path,
            size=size,
            jitter_px=cfg.jitter_px,
            rng=rng,
            vertical=vertical,
        )
    else:
        scale = 2
        hi_res = max(64, size * scale)
        font = _load_font(font_path, int(hi_res * 0.78))
        raw = Image.new("L", (hi_res * 2, hi_res * 2), color=0)
        draw = ImageDraw.Draw(raw)
        draw.text((hi_res, hi_res), glyph_char, fill=255, font=font, anchor="mm")
        canvas = _fit_glyph_square(raw, hi_res)

    if cfg.vn_profile_probs:
        profile = _sample_vn_profile(cfg.vn_profile_probs, rng)
        if profile == "vn_composite":
            out = _composite_vn(canvas, size=size, scale=scale, rng=rng)
            return _apply_post_degradations(out, size=size, cfg=cfg, rng=rng)
        if profile in ("clean_bow", "clean_wob"):
            downsampled = canvas.resize((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(downsampled, dtype=np.float32)
            if profile == "clean_bow":
                arr = 255.0 - arr
            return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        # mild_bow or mild_wob
        canvas = _apply_mild_ops(canvas, cfg, rng)
        if cfg.outline_p > 0.0 and float(rng.random()) < cfg.outline_p:
            arr = _composite_filled_outline(canvas, size=size, scale=scale, rng=rng)
        else:
            downsampled = canvas.resize((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(downsampled, dtype=np.float32)
            if profile == "mild_bow":
                arr = 255.0 - arr
        if cfg.noise_std > 0.0:
            arr = arr + rng.normal(0.0, cfg.noise_std, size=arr.shape).astype(np.float32)
        out = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return _apply_post_degradations(out, size=size, cfg=cfg, rng=rng)

    # Legacy independent-op mode when vn_profile_probs is None or empty.
    canvas = _apply_mild_ops(canvas, cfg, rng)
    if cfg.outline_p > 0.0 and float(rng.random()) < cfg.outline_p:
        arr = _composite_filled_outline(canvas, size=size, scale=scale, rng=rng)
    else:
        downsampled = canvas.resize((size, size), Image.Resampling.LANCZOS)
        arr = np.asarray(downsampled, dtype=np.float32)
        if cfg.invert_p > 0.0 and float(rng.random()) < cfg.invert_p:
            arr = 255.0 - arr

    if cfg.noise_std > 0.0:
        arr = arr + rng.normal(0.0, cfg.noise_std, size=arr.shape).astype(np.float32)

    out = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return _apply_post_degradations(out, size=size, cfg=cfg, rng=rng)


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

    repo_fonts = Path(__file__).resolve().parents[2] / "data" / "fonts"

    if sys.platform == "win32":
        candidates = [Path(r"C:\Windows\Fonts")]
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
        if repo_fonts.is_dir():
            candidates.append(repo_fonts)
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

    if repo_fonts.is_dir():
        paths.update(_scan_font_dir(repo_fonts))

    return sorted(paths)
