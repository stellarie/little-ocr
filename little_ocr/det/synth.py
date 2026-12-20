from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from little_ocr.det.targets import (
    DetSample,
    encode_orientation,
    rasterize_line_kernel,
)
from little_ocr.v2.render import VERTICAL_PUNCT_MAP, discover_cjk_fonts

_CJK_FONT_HINTS: tuple[str, ...] = (
    "meiryo",
    "yugoth",
    "yumin",
    "msgothic",
    "msmincho",
    "noto",
    "sourcehan",
    "hiragino",
    "biz-ud",
    "uddigi",
    "simhei",
    "simsun",
    "msyh",
    "malgun",
    "mincho",
    "gothic",
    "cjk",
    "jp",
)

_JP_PHRASES: tuple[str, ...] = (
    "「本当にそれでいいのか？」",
    "「大丈夫、私に任せて！」",
    "今日の放課後、屋上で待ってるね。",
    "静かな夜風が窓を揺らした。",
    "そんなこと言われても困るよ…",
    "次の目的地は北の遺跡だ。",
    "レベルが12に上がった！",
    "HPが350回復した。",
    "セーブデータを読み込みますか？",
    "第3章・星降る夜の約束",
    "「ちょっと待って、今の音は？」",
    "選択肢を選んでください。",
    "営業中 10:00〜21:00",
    "立入禁止・関係者以外",
    "珈琲と紅茶の店・月光",
    "特急 渋谷・新宿方面",
    "「ありがとう、助かったよ」",
    "記憶の欠片を手に入れた。",
    "風が強く吹いている…",
    "「もう時間がないんだ！」",
)

_JP_NAMES: tuple[str, ...] = (
    "美咲",
    "悠真",
    "さくら",
    "レン",
    "アリス",
    "健太",
    "真白",
    "ソラ",
    "千鶴",
    "ハルカ",
)

_JP_CHARS: str = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
    "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
    "日月火水木金土山川森海空星風雨雪花光影心夢声道時世界人手目口言葉物語約束記憶未来希望"
    "0123456789！？。「」・ー"
)

_FURIGANA_KANA: str = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
)


def _is_kanji(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF


@dataclass
class SynthConfig:
    """Configuration for synthetic VN/game/sign detection sample generation."""

    width: int = 320
    height: int = 180
    out_stride: int = 2
    min_font_px: int = 12
    max_font_px: int = 38
    max_tilt_deg: float = 45.0
    p_vertical: float = 0.25
    p_tilted: float = 0.30
    p_vn_box: float = 0.45
    p_nameplate: float = 0.30
    p_hard_neg_only: float = 0.10
    p_ui_chrome: float = 0.55
    p_anime_textures: float = 0.55
    p_furigana: float = 0.35


@lru_cache(maxsize=1)
def _default_fonts() -> tuple[str, ...]:
    discovered = discover_cjk_fonts()
    if not discovered:
        return ()
    preferred = [
        p for p in discovered if any(h in Path(p).name.lower() for h in _CJK_FONT_HINTS)
    ]
    return tuple(preferred if preferred else discovered)


@lru_cache(maxsize=256)
def _load_font(
    font_path: str | None, pixel_size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        try:
            return ImageFont.truetype(font_path, size=pixel_size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=pixel_size)
    except TypeError:
        return ImageFont.load_default()


def _pick_font_path(rng: np.random.Generator, fonts: list[str] | None) -> str | None:
    pool = tuple(fonts) if fonts is not None else _default_fonts()
    if not pool:
        return None
    return pool[int(rng.integers(0, len(pool)))]


def _sample_text(rng: np.random.Generator, min_len: int = 4, max_len: int = 14) -> str:
    if float(rng.random()) < 0.65:
        phrase = _JP_PHRASES[int(rng.integers(0, len(_JP_PHRASES)))]
        if len(phrase) <= max_len:
            return phrase
        start = int(rng.integers(0, max(1, len(phrase) - max_len + 1)))
        return phrase[start : start + max_len]
    length = int(rng.integers(min_len, max_len + 1))
    idx = rng.integers(0, len(_JP_CHARS), size=length)
    return "".join(_JP_CHARS[int(i)] for i in idx)


def _make_background(rng: np.random.Generator, w: int, h: int) -> Image.Image:
    """Procedural anime-style gradient + soft blobs + high-frequency hard negatives."""
    c0 = rng.integers(25, 235, size=3).astype(np.float32)
    c1 = rng.integers(25, 235, size=3).astype(np.float32)
    c2 = rng.integers(25, 235, size=3).astype(np.float32)

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    mode = int(rng.integers(0, 3))
    if mode == 0:
        t = ys
    elif mode == 1:
        t = xs
    else:
        t = 0.5 * (xs + ys)

    mid = float(rng.uniform(0.3, 0.7))
    w1 = np.clip(t / max(mid, 1e-4), 0.0, 1.0)[..., None]
    w2 = np.clip((t - mid) / max(1.0 - mid, 1e-4), 0.0, 1.0)[..., None]
    grad = np.where(t[..., None] < mid, c0 * (1.0 - w1) + c1 * w1, c1 * (1.0 - w2) + c2 * w2)

    # Soft color blobs
    n_blobs = int(rng.integers(2, 6))
    for _ in range(n_blobs):
        bx = float(rng.uniform(0.0, 1.0))
        by = float(rng.uniform(0.0, 1.0))
        sigma = float(rng.uniform(0.08, 0.28))
        alpha = float(rng.uniform(0.15, 0.45))
        color = rng.integers(20, 250, size=3).astype(np.float32)
        dist2 = (xs - bx) ** 2 + (ys - by) ** 2
        blob = np.exp(-dist2 / (2.0 * sigma * sigma))[..., None] * alpha
        grad = grad * (1.0 - blob) + color * blob

    # High-frequency lace / crosshatch / grid / fabric textures (hard negatives)
    tex_kind = int(rng.integers(0, 4))
    tex_amp = float(rng.uniform(10.0, 38.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if tex_kind == 0:
        # Crosshatch
        step = float(rng.uniform(4.0, 9.0))
        pat = ((np.sin(2.0 * math.pi * (xx + yy) / step) > 0.75) | (np.sin(2.0 * math.pi * (xx - yy) / step) > 0.75)).astype(np.float32)
        grad += (pat[..., None] - 0.3) * tex_amp
    elif tex_kind == 1:
        # Grid / fabric weave
        step_x = float(rng.uniform(4.0, 10.0))
        step_y = float(rng.uniform(4.0, 10.0))
        pat = (np.sin(2.0 * math.pi * xx / step_x) * np.sin(2.0 * math.pi * yy / step_y))[..., None]
        grad += pat * tex_amp
    elif tex_kind == 2:
        # Lace-like scalloped dots
        step = float(rng.uniform(6.0, 12.0))
        pat = (np.cos(2.0 * math.pi * xx / step) + np.cos(2.0 * math.pi * yy / step)) * 0.5
        grad += (pat > 0.55).astype(np.float32)[..., None] * tex_amp

    bg = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(bg, "RGBA")

    # Sharp geometric HUD/window borders (hard negatives)
    if float(rng.random()) < 0.75:
        n_frames = int(rng.integers(1, 4))
        for _ in range(n_frames):
            x0 = int(rng.integers(2, max(3, w // 2)))
            y0 = int(rng.integers(2, max(3, h // 2)))
            x1 = int(rng.integers(min(w - 2, x0 + 20), max(min(w - 1, x0 + 21), w - 2)))
            y1 = int(rng.integers(min(h - 2, y0 + 12), max(min(h - 1, y0 + 13), h - 2)))
            col = (
                int(rng.integers(160, 255)),
                int(rng.integers(160, 255)),
                int(rng.integers(160, 255)),
                int(rng.integers(110, 220)),
            )
            draw.rectangle([x0, y0, x1, y1], outline=col, width=int(rng.integers(1, 3)))
            if float(rng.random()) < 0.5:
                bar_y = min(y1 - 2, y0 + int(rng.integers(4, 10)))
                draw.line([(x0 + 2, bar_y), (x1 - 2, bar_y)], fill=col, width=1)

    return bg


def _draw_screentone_halftone(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Overlay a rotated manga screentone / halftone dot patch."""
    pw = int(rng.integers(max(24, w // 4), max(25, w)))
    ph = int(rng.integers(max(24, h // 4), max(25, h)))
    x0 = int(rng.integers(0, max(1, w - pw + 1)))
    y0 = int(rng.integers(0, max(1, h - ph + 1)))

    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    angle = math.radians(float(rng.choice([0.0, 15.0, 30.0, 45.0])))
    ca, sa = math.cos(angle), math.sin(angle)
    rx = xx * ca - yy * sa
    ry = xx * sa + yy * ca

    pitch = float(rng.uniform(4.5, 9.5))
    gx = (rx % pitch) - 0.5 * pitch
    gy = (ry % pitch) - 0.5 * pitch
    dist = np.sqrt(gx * gx + gy * gy)

    # Gradient dot radius across the patch
    grad_t = (xx / max(1.0, float(pw - 1))) if float(rng.random()) < 0.5 else (yy / max(1.0, float(ph - 1)))
    if float(rng.random()) < 0.5:
        grad_t = 1.0 - grad_t
    r_min = pitch * float(rng.uniform(0.10, 0.22))
    r_max = pitch * float(rng.uniform(0.32, 0.46))
    radius = r_min + (r_max - r_min) * grad_t

    dots = (dist <= radius).astype(np.uint8)
    dark = float(rng.random()) < 0.7
    col = (
        int(rng.integers(10, 45)) if dark else int(rng.integers(215, 255)),
        int(rng.integers(10, 45)) if dark else int(rng.integers(215, 255)),
        int(rng.integers(15, 55)) if dark else int(rng.integers(215, 255)),
    )
    alpha_val = int(rng.integers(85, 195))
    rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    rgba[..., 0] = col[0]
    rgba[..., 1] = col[1]
    rgba[..., 2] = col[2]
    rgba[..., 3] = dots * alpha_val
    canvas.alpha_composite(Image.fromarray(rgba, mode="RGBA"), dest=(x0, y0))


def _draw_speed_lines(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw manga radial speed lines or parallel motion hatching."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    dark = float(rng.random()) < 0.65
    base_c = int(rng.integers(10, 45)) if dark else int(rng.integers(220, 255))
    alpha = int(rng.integers(110, 220))
    col = (base_c, base_c, min(255, base_c + 10), alpha)

    if float(rng.random()) < 0.65:
        # Radial action lines around a focal point
        fx = float(rng.uniform(w * 0.15, w * 0.85))
        fy = float(rng.uniform(h * 0.15, h * 0.85))
        r_in = float(rng.uniform(min(w, h) * 0.14, min(w, h) * 0.34))
        r_out = math.hypot(w, h) * 0.85
        n_rays = int(rng.integers(22, 48))
        angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
        angles += rng.uniform(-0.04, 0.04, size=n_rays)
        for ang in angles:
            r0 = r_in * float(rng.uniform(0.85, 1.25))
            x0 = fx + math.cos(float(ang)) * r0
            y0 = fy + math.sin(float(ang)) * r0
            x1 = fx + math.cos(float(ang)) * r_out
            y1 = fy + math.sin(float(ang)) * r_out
            draw.line([(x0, y0), (x1, y1)], fill=col, width=int(rng.integers(1, 3)))
    else:
        # Parallel motion streaks across a horizontal or diagonal band
        n_lines = int(rng.integers(14, 32))
        slope = float(rng.uniform(-0.35, 0.35))
        for _ in range(n_lines):
            y0 = float(rng.uniform(0, h))
            x0 = float(rng.uniform(0, w * 0.5))
            length = float(rng.uniform(w * 0.25, w * 0.85))
            x1 = x0 + length
            y1 = y0 + length * slope
            draw.line([(x0, y0), (x1, y1)], fill=col, width=int(rng.integers(1, 3)))


def _draw_hair_eye_strokes(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw high-contrast anime hair strand curves and/or eye/eyelash arcs."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    if float(rng.random()) < 0.55:
        # Sweeping hair strand cluster (quadratic Bezier polylines)
        root_x = float(rng.uniform(w * 0.1, w * 0.9))
        root_y = float(rng.uniform(-h * 0.1, h * 0.35))
        n_strands = int(rng.integers(6, 13))
        hair_rgb = (
            int(rng.integers(20, 120)),
            int(rng.integers(15, 100)),
            int(rng.integers(30, 140)),
        )
        ts = np.linspace(0.0, 1.0, 14, dtype=np.float32)
        for i in range(n_strands):
            spread = (i - 0.5 * n_strands) * float(rng.uniform(5.0, 11.0))
            p0 = np.array([root_x + spread * 0.3, root_y], dtype=np.float32)
            p1 = np.array(
                [root_x + spread + float(rng.uniform(-22, 22)), root_y + h * float(rng.uniform(0.25, 0.55))],
                dtype=np.float32,
            )
            p2 = np.array(
                [root_x + spread * 1.4 + float(rng.uniform(-18, 18)), root_y + h * float(rng.uniform(0.55, 0.95))],
                dtype=np.float32,
            )
            pts = ((1.0 - ts)[:, None] ** 2) * p0 + (2.0 * (1.0 - ts) * ts)[:, None] * p1 + (ts[:, None] ** 2) * p2
            poly = [(float(x), float(y)) for x, y in pts]
            draw.line(poly, fill=(*hair_rgb, 210), width=int(rng.integers(2, 4)))
            # Thin crisp dark edge alongside the strand
            poly_off = [(x + 1.5, y) for x, y in poly]
            draw.line(poly_off, fill=(15, 12, 22, 200), width=1)
    else:
        # Stylized anime eye: thick curved upper eyelash, iris ring, specular highlights
        cx = float(rng.uniform(w * 0.2, w * 0.8))
        cy = float(rng.uniform(h * 0.22, h * 0.72))
        rx = float(rng.uniform(18.0, min(42.0, w * 0.2)))
        ry = rx * float(rng.uniform(0.45, 0.72))
        # Sclera & iris
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(245, 245, 250, 215))
        ir = ry * 0.82
        iris_col = (
            int(rng.integers(40, 220)),
            int(rng.integers(60, 210)),
            int(rng.integers(90, 245)),
            235,
        )
        draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=iris_col, outline=(20, 18, 30, 240), width=2)
        pr = ir * 0.42
        draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=(18, 16, 26, 245))
        # Specular highlights
        hr = max(2.0, ir * 0.25)
        draw.ellipse([cx - ir * 0.45 - hr, cy - ir * 0.45 - hr, cx - ir * 0.45 + hr, cy - ir * 0.45 + hr], fill=(255, 255, 255, 245))
        # Thick upper eyelash curve
        ts = np.linspace(-1.05, 1.05, 16, dtype=np.float32)
        lash_pts = [(float(cx + rx * t), float(cy - ry * (1.0 - 0.85 * t * t) - 1.5)) for t in ts]
        draw.line(lash_pts, fill=(15, 12, 22, 245), width=int(rng.integers(3, 5)))
        # Thin lower lid arc
        lid_pts = [(float(cx + rx * 0.75 * t), float(cy + ry * (1.0 - 0.65 * t * t))) for t in ts[2:-2]]
        draw.line(lid_pts, fill=(35, 30, 45, 200), width=1)


def _draw_speech_bubble_tail(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw an empty manga speech bubble with a sharp triangular tail (zero text)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    bw = int(rng.integers(max(32, w // 5), max(33, w // 2)))
    bh = int(rng.integers(max(22, h // 5), max(23, h // 2)))
    x0 = int(rng.integers(6, max(7, w - bw - 6)))
    y0 = int(rng.integers(6, max(7, h - bh - 14)))
    x1, y1 = x0 + bw, y0 + bh

    fill_col = (250, 250, 252, int(rng.integers(205, 248)))
    outline_col = (20, 20, 28, 240)
    outline_w = int(rng.integers(2, 4))
    if float(rng.random()) < 0.55:
        draw.ellipse([x0, y0, x1, y1], fill=fill_col, outline=outline_col, width=outline_w)
    else:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=min(12, bh // 3), fill=fill_col, outline=outline_col, width=outline_w)

    # Triangular tail extending from bottom edge
    tx_base = float(rng.uniform(x0 + bw * 0.25, x1 - bw * 0.25))
    tail_dx = float(rng.uniform(-18.0, 18.0))
    tail_dy = float(rng.uniform(10.0, min(28.0, max(11.0, h - y1 - 2))))
    tail_pts = [
        (tx_base - 6.0, float(y1 - 2)),
        (tx_base + 6.0, float(y1 - 2)),
        (tx_base + tail_dx, float(y1) + tail_dy),
    ]
    draw.polygon(tail_pts, fill=fill_col, outline=outline_col)


def _draw_starburst_floral_corners(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw decorative starbursts and floral corner flourishes."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    col = (
        int(rng.integers(210, 255)),
        int(rng.integers(190, 255)),
        int(rng.integers(140, 255)),
        int(rng.integers(160, 235)),
    )
    outline = (25, 20, 35, 190)

    n_stars = int(rng.integers(2, 6))
    for _ in range(n_stars):
        cx = float(rng.uniform(12, max(13, w - 12)))
        cy = float(rng.uniform(12, max(13, h - 12)))
        n_pts = int(rng.choice([4, 6, 8]))
        r_out = float(rng.uniform(8.0, 22.0))
        r_in = r_out * float(rng.uniform(0.25, 0.45))
        verts: list[tuple[float, float]] = []
        for k in range(2 * n_pts):
            ang = k * math.pi / n_pts
            r = r_out if (k % 2 == 0) else r_in
            verts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        draw.polygon(verts, fill=col, outline=outline)

    # Floral corner rosettes
    corner_pad = 14
    corners = [(corner_pad, corner_pad), (w - corner_pad, corner_pad), (corner_pad, h - corner_pad), (w - corner_pad, h - corner_pad)]
    for cx, cy in corners:
        for k in range(5):
            ang = k * (2.0 * math.pi / 5.0)
            px = cx + math.cos(ang) * 5.0
            py = cy + math.sin(ang) * 5.0
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], outline=col, width=1)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=col)


def _draw_anime_manga_distractors(
    canvas: Image.Image,
    rng: np.random.Generator,
    w: int,
    h: int,
    *,
    min_items: int = 1,
    max_items: int = 3,
) -> None:
    """Draw a deterministic subset of anime/manga hard-negative textures."""
    primitives = (
        _draw_screentone_halftone,
        _draw_speed_lines,
        _draw_hair_eye_strokes,
        _draw_speech_bubble_tail,
        _draw_starburst_floral_corners,
    )
    count = int(rng.integers(min_items, max_items + 1))
    chosen = rng.choice(len(primitives), size=min(count, len(primitives)), replace=False)
    for idx in chosen:
        primitives[int(idx)](canvas, rng, w, h)


def _draw_ornate_dialog_frame(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw a double-bordered VN dialogue frame with corner brackets (no text)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    fw = int(rng.integers(max(60, w // 3), max(61, int(w * 0.88))))
    fh = int(rng.integers(max(28, h // 5), max(29, int(h * 0.45))))
    x0 = int(rng.integers(4, max(5, w - fw - 4)))
    y0 = int(rng.integers(4, max(5, h - fh - 4)))
    x1, y1 = x0 + fw, y0 + fh

    fill = (16, 20, 36, int(rng.integers(120, 200)))
    outer = (
        int(rng.integers(200, 255)),
        int(rng.integers(190, 245)),
        int(rng.integers(140, 235)),
        230,
    )
    inner = (230, 235, 245, 175)
    draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outer, width=2)
    if fw > 12 and fh > 12:
        draw.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], outline=inner, width=1)
    # Corner L-brackets
    bl = min(10, fw // 6, fh // 4)
    for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        draw.line([(cx, cy), (cx + dx * bl, cy)], fill=outer, width=3)
        draw.line([(cx, cy), (cx, cy + dy * bl)], fill=outer, width=3)


def _draw_beveled_buttons(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw 1-4 beveled 3D UI buttons (zero text)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    n_btns = int(rng.integers(1, 5))
    btn_w = int(rng.integers(28, max(29, min(72, w // 3))))
    btn_h = int(rng.integers(12, max(13, min(26, h // 6))))
    horiz = float(rng.random()) < 0.6
    gap = int(rng.integers(4, 10))
    total_w = n_btns * btn_w + (n_btns - 1) * gap if horiz else btn_w
    total_h = btn_h if horiz else n_btns * btn_h + (n_btns - 1) * gap
    x0 = int(rng.integers(4, max(5, w - total_w - 4)))
    y0 = int(rng.integers(4, max(5, h - total_h - 4)))

    base = (
        int(rng.integers(45, 130)),
        int(rng.integers(55, 145)),
        int(rng.integers(85, 180)),
        225,
    )
    hi = (min(255, base[0] + 95), min(255, base[1] + 95), min(255, base[2] + 95), 240)
    lo = (max(0, base[0] - 40), max(0, base[1] - 40), max(0, base[2] - 40), 240)

    for i in range(n_btns):
        bx = x0 + (i * (btn_w + gap) if horiz else 0)
        by = y0 + (0 if horiz else i * (btn_h + gap))
        bx1, by1 = bx + btn_w, by + btn_h
        if bx1 >= w or by1 >= h:
            break
        draw.rectangle([bx, by, bx1, by1], fill=base)
        draw.line([(bx, by), (bx1, by)], fill=hi, width=2)
        draw.line([(bx, by), (bx, by1)], fill=hi, width=2)
        draw.line([(bx, by1), (bx1, by1)], fill=lo, width=2)
        draw.line([(bx1, by), (bx1, by1)], fill=lo, width=2)


def _draw_status_bars(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw HP/MP status bars and progress meters with tick marks."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    n_bars = int(rng.integers(1, 4))
    bar_w = int(rng.integers(max(48, w // 4), max(49, min(140, int(w * 0.65)))))
    bar_h = int(rng.integers(7, 14))
    x0 = int(rng.integers(6, max(7, w - bar_w - 6)))
    y0 = int(rng.integers(6, max(7, h - n_bars * (bar_h + 6) - 6)))
    colors = (
        (225, 58, 68, 240),
        (56, 155, 240, 240),
        (72, 210, 105, 240),
        (240, 185, 52, 240),
    )

    for i in range(n_bars):
        by = y0 + i * (bar_h + 5)
        if by + bar_h >= h - 2:
            break
        draw.rectangle([x0, by, x0 + bar_w, by + bar_h], fill=(18, 20, 28, 225), outline=(225, 230, 240, 230), width=1)
        frac = float(rng.uniform(0.18, 0.96))
        fill_w = max(2, int(round((bar_w - 2) * frac)))
        col = colors[int(rng.integers(0, len(colors)))]
        draw.rectangle([x0 + 1, by + 1, x0 + 1 + fill_w, by + bar_h - 1], fill=col)
        # Top glossy highlight
        draw.line([(x0 + 2, by + 2), (x0 + fill_w, by + 2)], fill=(255, 255, 255, 130), width=1)
        # Tick notches
        n_ticks = int(rng.integers(3, 7))
        for t in range(1, n_ticks):
            tx = x0 + int(round(bar_w * t / n_ticks))
            draw.line([(tx, by + 1), (tx, by + bar_h - 1)], fill=(15, 15, 22, 160), width=1)


def _draw_menu_dividers_and_grids(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw decorative menu dividers and inventory/table grid lines."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    col = (
        int(rng.integers(190, 255)),
        int(rng.integers(190, 255)),
        int(rng.integers(200, 255)),
        int(rng.integers(160, 235)),
    )
    if float(rng.random()) < 0.5:
        # Decorative horizontal divider with center diamond
        y = int(rng.integers(12, max(13, h - 12)))
        x0 = int(rng.integers(8, max(9, w // 4)))
        x1 = int(rng.integers(max(x0 + 30, w // 2), max(x0 + 31, w - 8)))
        xm = (x0 + x1) // 2
        draw.line([(x0, y), (x1, y)], fill=col, width=int(rng.integers(1, 3)))
        d = 4
        draw.polygon([(xm, y - d), (xm + d, y), (xm, y + d), (xm - d, y)], fill=col)
    else:
        # Inventory / stat table grid
        cols = int(rng.integers(3, 6))
        rows = int(rng.integers(2, 4))
        cell_w = int(rng.integers(16, max(17, min(32, (w - 16) // cols))))
        cell_h = int(rng.integers(14, max(15, min(28, (h - 16) // rows))))
        gw, gh = cols * cell_w, rows * cell_h
        x0 = int(rng.integers(4, max(5, w - gw - 4)))
        y0 = int(rng.integers(4, max(5, h - gh - 4)))
        draw.rectangle([x0, y0, x0 + gw, y0 + gh], fill=(18, 22, 34, 150), outline=col, width=1)
        for c in range(1, cols):
            cx = x0 + c * cell_w
            draw.line([(cx, y0), (cx, y0 + gh)], fill=col, width=1)
        for r in range(1, rows):
            ry = y0 + r * cell_h
            draw.line([(x0, ry), (x0 + gw, ry)], fill=col, width=1)


def _draw_ui_icons_badges(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw geometric UI icons/badges (shields, gems, emblems — zero text)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    n_icons = int(rng.integers(2, 5))
    for _ in range(n_icons):
        r = float(rng.uniform(7.0, 15.0))
        cx = float(rng.uniform(r + 4, max(r + 5, w - r - 4)))
        cy = float(rng.uniform(r + 4, max(r + 5, h - r - 4)))
        fill = (
            int(rng.integers(70, 245)),
            int(rng.integers(70, 245)),
            int(rng.integers(70, 245)),
            230,
        )
        outline = (240, 242, 250, 240)
        kind = int(rng.integers(0, 3))
        if kind == 0:
            # Shield polygon
            pts = [
                (cx - r * 0.85, cy - r * 0.8),
                (cx + r * 0.85, cy - r * 0.8),
                (cx + r * 0.85, cy + r * 0.1),
                (cx, cy + r),
                (cx - r * 0.85, cy + r * 0.1),
            ]
            draw.polygon(pts, fill=fill, outline=outline)
        elif kind == 1:
            # Circular emblem with inner ring
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=2)
            draw.ellipse([cx - r * 0.5, cy - r * 0.5, cx + r * 0.5, cy + r * 0.5], outline=outline, width=1)
        else:
            # Diamond gem
            pts = [(cx, cy - r), (cx + r * 0.75, cy), (cx, cy + r), (cx - r * 0.75, cy)]
            draw.polygon(pts, fill=fill, outline=outline)


def _draw_nameplate_bars_and_hairlines(
    canvas: Image.Image, rng: np.random.Generator, w: int, h: int
) -> None:
    """Draw decorative VN nameplate accent bars and thin horizontal panel hairlines (zero text)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    n_items = int(rng.integers(2, 5))
    for _ in range(n_items):
        col = (
            int(rng.integers(185, 255)),
            int(rng.integers(180, 255)),
            int(rng.integers(160, 255)),
            int(rng.integers(150, 235)),
        )
        shadow = (12, 14, 24, int(rng.integers(110, 185)))
        if float(rng.random()) < 0.5:
            # Decorative VN nameplate bar with angled/capped ends
            bar_w = int(rng.integers(max(36, w // 6), max(37, w // 2)))
            bar_h = int(rng.integers(2, 5))
            x0 = int(rng.integers(6, max(7, w - bar_w - 6)))
            y0 = int(rng.integers(8, max(9, h - bar_h - 8)))
            draw.rectangle([x0 + 1, y0 + 1, x0 + bar_w + 1, y0 + bar_h + 1], fill=shadow)
            draw.rectangle([x0, y0, x0 + bar_w, y0 + bar_h], fill=col)
            # Small vertical end-cap accent
            cap_h = bar_h + 4
            draw.rectangle([x0, y0 - 2, x0 + 3, y0 - 2 + cap_h], fill=col)
        else:
            # Thin horizontal panel hairline (1-2px) with optional paired shadow hairline
            y = int(rng.integers(8, max(9, h - 8)))
            x0 = int(rng.integers(4, max(5, w // 4)))
            x1 = int(rng.integers(max(x0 + 40, w // 2), max(x0 + 41, w - 4)))
            lw = int(rng.integers(1, 3))
            draw.line([(x0, y + lw), (x1, y + lw)], fill=shadow, width=1)
            draw.line([(x0, y), (x1, y)], fill=col, width=lw)


def _draw_ui_chrome_distractors(
    canvas: Image.Image,
    rng: np.random.Generator,
    w: int,
    h: int,
    *,
    min_items: int = 1,
    max_items: int = 3,
) -> None:
    """Draw a deterministic subset of UI chrome hard negatives."""
    primitives = (
        _draw_ornate_dialog_frame,
        _draw_beveled_buttons,
        _draw_status_bars,
        _draw_menu_dividers_and_grids,
        _draw_ui_icons_badges,
        _draw_nameplate_bars_and_hairlines,
    )
    count = int(rng.integers(min_items, max_items + 1))
    chosen = rng.choice(len(primitives), size=min(count, len(primitives)), replace=False)
    for idx in chosen:
        primitives[int(idx)](canvas, rng, w, h)


def _draw_vn_box(
    canvas: Image.Image,
    rng: np.random.Generator,
    box: tuple[int, int, int, int],
) -> None:
    """Draw a translucent VN dialog box (40-85% alpha dark/navy/tinted/gradient)."""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    alpha = int(round(float(rng.uniform(0.40, 0.85)) * 255.0))
    palettes = [
        ((10, 14, 28), (22, 32, 58)),
        ((16, 16, 22), (34, 34, 46)),
        ((28, 14, 36), (52, 24, 62)),
        ((12, 28, 34), (20, 48, 56)),
    ]
    c_top, c_bot = palettes[int(rng.integers(0, len(palettes)))]
    ys = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None, None]
    rgb = np.array(c_top, dtype=np.float32) * (1.0 - ys) + np.array(c_bot, dtype=np.float32) * ys
    rgb = np.broadcast_to(rgb, (bh, bw, 3)).astype(np.uint8)
    a = np.full((bh, bw, 1), alpha, dtype=np.uint8)
    patch = Image.fromarray(np.concatenate([rgb, a], axis=-1), mode="RGBA")
    canvas.alpha_composite(patch, dest=(x0, y0))

    draw = ImageDraw.Draw(canvas, "RGBA")
    border_col = (
        int(rng.integers(170, 255)),
        int(rng.integers(180, 255)),
        int(rng.integers(200, 255)),
        min(255, alpha + 30),
    )
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=border_col, width=1)


def _pick_text_style(
    rng: np.random.Generator, is_nameplate: bool = False
) -> tuple[tuple[int, int, int], tuple[int, int, int], int, tuple[int, int]]:
    """Return (fill_rgb, outline_rgb, outline_px, shadow_offset)."""
    if is_nameplate:
        fills = [(255, 224, 96), (255, 186, 73), (255, 242, 160), (140, 235, 255)]
        fill = fills[int(rng.integers(0, len(fills)))]
        outline = (18, 14, 22)
        return fill, outline, int(rng.integers(1, 3)), (1, 1)

    r = float(rng.random())
    if r < 0.55:
        fill = (250, 250, 252)
    elif r < 0.80:
        fill = (255, 220, 88)
    else:
        fill = (
            int(rng.integers(180, 256)),
            int(rng.integers(180, 256)),
            int(rng.integers(180, 256)),
        )
    outline = (
        int(rng.integers(5, 35)),
        int(rng.integers(5, 35)),
        int(rng.integers(10, 45)),
    )
    outline_px = int(rng.integers(1, 3))
    shadow_dx = int(rng.integers(1, 3))
    shadow_dy = int(rng.integers(1, 3))
    return fill, outline, outline_px, (shadow_dx, shadow_dy)


def _render_horizontal_line_layers(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int],
    outline_px: int,
    shadow_offset: tuple[int, int],
) -> tuple[Image.Image, Image.Image, float, float]:
    """Render a horizontal line into (styled_rgba, core_ink_L, core_w, core_h)."""
    dummy = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    pad = max(outline_px + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 2, 4)

    cw = tw + 2 * pad
    ch = th + 2 * pad
    tx = pad - bbox[0]
    ty = pad - bbox[1]

    styled = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(styled, "RGBA")
    sx, sy = shadow_offset
    sdraw.text((tx + sx, ty + sy), text, font=font, fill=(0, 0, 0, 145))
    sdraw.text(
        (tx, ty),
        text,
        font=font,
        fill=(*fill_rgb, 255),
        stroke_width=outline_px,
        stroke_fill=(*outline_rgb, 255),
    )

    core = Image.new("L", (cw, ch), 0)
    cdraw = ImageDraw.Draw(core)
    cdraw.text((tx, ty), text, font=font, fill=255)
    return styled, core, float(tw), float(th)


def _draw_furigana_above_line(
    canvas: Image.Image,
    rng: np.random.Generator,
    *,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_path: str | None,
    font_px: int,
    center_xy: tuple[float, float],
    tw: float,
    th: float,
    fill_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int],
    outline_px: int,
    shadow_offset: tuple[int, int],
) -> bool:
    """Render synthetic furigana/ruby text above kanji runs onto canvas only (not line_kernel)."""
    kanji_runs: list[tuple[int, int]] = []
    idx = 0
    while idx < len(text):
        if _is_kanji(text[idx]):
            start = idx
            while idx < len(text) and _is_kanji(text[idx]):
                idx += 1
            kanji_runs.append((start, idx))
        else:
            idx += 1
    if not kanji_runs:
        return False

    ruby_px = max(6, int(round(font_px * float(rng.uniform(0.35, 0.45)))))
    ruby_font = _load_font(font_path, ruby_px)
    ruby_outline = max(1, outline_px // 2)
    ruby_shadow = (min(1, shadow_offset[0]), min(1, shadow_offset[1]))

    dummy = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    line_x0 = center_xy[0] - tw / 2.0
    line_y0 = center_xy[1] - th / 2.0
    gap_px = float(rng.uniform(1.0, 2.5))

    rendered_any = False
    for start, end in kanji_runs:
        prefix_w = float(dummy.textlength(text[:start], font=font)) if start > 0 else 0.0
        run_w = float(dummy.textlength(text[start:end], font=font))
        if run_w <= 1.0:
            continue
        n_kana = min(4, max(1, int(rng.integers(1, max(2, (end - start) * 2 + 1)))))
        k_idx = rng.integers(0, len(_FURIGANA_KANA), size=n_kana)
        ruby_text = "".join(_FURIGANA_KANA[int(i)] for i in k_idx)

        styled, _core, _rw, rh = _render_horizontal_line_layers(
            ruby_text,
            ruby_font,
            fill_rgb,
            outline_rgb,
            ruby_outline,
            ruby_shadow,
        )
        ruby_cx = line_x0 + prefix_w + run_w / 2.0
        ruby_cy = line_y0 - gap_px - rh / 2.0
        if ruby_cy - rh / 2.0 < 1.0:
            continue
        pw, ph = styled.size
        rx0 = int(round(ruby_cx - pw / 2.0))
        ry0 = int(round(ruby_cy - ph / 2.0))
        canvas.alpha_composite(styled, dest=(rx0, ry0))
        rendered_any = True
    return rendered_any


def _render_vertical_line_layers(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_px: int,
    fill_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int],
    outline_px: int,
    shadow_offset: tuple[int, int],
) -> tuple[Image.Image, Image.Image, float, float]:
    """Render a vertical column (top-to-bottom) into (styled_rgba, core_ink_L, col_w, col_h)."""
    mapped = [VERTICAL_PUNCT_MAP.get(ch, ch) for ch in text]
    step_y = max(1, int(round(font_px * 1.05)))
    col_w = max(1, int(round(font_px * 1.05)))
    col_h = max(1, step_y * len(mapped))
    pad = max(outline_px + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 2, 4)

    cw = col_w + 2 * pad
    ch = col_h + 2 * pad
    styled = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(styled, "RGBA")
    core = Image.new("L", (cw, ch), 0)
    cdraw = ImageDraw.Draw(core)

    sx, sy = shadow_offset
    cx = pad + col_w / 2.0
    for idx, ch in enumerate(mapped):
        cy = pad + idx * step_y + step_y / 2.0
        sdraw.text((cx + sx, cy + sy), ch, font=font, fill=(0, 0, 0, 145), anchor="mm")
        sdraw.text(
            (cx, cy),
            ch,
            font=font,
            fill=(*fill_rgb, 255),
            stroke_width=outline_px,
            stroke_fill=(*outline_rgb, 255),
            anchor="mm",
        )
        cdraw.text((cx, cy), ch, font=font, fill=255, anchor="mm")

    return styled, core, float(col_w), float(col_h)


def _paste_line(
    canvas: Image.Image,
    core_canvas: Image.Image,
    styled: Image.Image,
    core: Image.Image,
    center_xy: tuple[float, float],
    angle_deg: float,
) -> None:
    """Composite a rendered line (optionally rotated) onto canvas and core_canvas."""
    if abs(angle_deg) > 1e-3:
        styled = styled.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
        core = core.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)

    pw, ph = styled.size
    x0 = int(round(center_xy[0] - pw / 2.0))
    y0 = int(round(center_xy[1] - ph / 2.0))

    canvas.alpha_composite(styled, dest=(x0, y0))

    # Max-composite core ink onto full-res core_canvas
    cw, ch = core_canvas.size
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    copy_w = min(pw - sx0, cw - dx0)
    copy_h = min(ph - sy0, ch - dy0)
    if copy_w > 0 and copy_h > 0:
        src_arr = np.asarray(core, dtype=np.uint8)[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
        dst_crop = core_canvas.crop((dx0, dy0, dx0 + copy_w, dy0 + copy_h))
        dst_arr = np.asarray(dst_crop, dtype=np.uint8)
        merged = np.maximum(dst_arr, src_arr)
        core_canvas.paste(Image.fromarray(merged, mode="L"), (dx0, dy0))


def _record_line_targets(
    line_kernel: np.ndarray,
    cos_2theta: np.ndarray,
    sin_2theta: np.ndarray,
    orient_mask: np.ndarray,
    lines_meta: list[dict[str, Any]],
    *,
    text: str,
    angle_deg: float,
    is_vertical: bool,
    font_px: int,
    center_xy: tuple[float, float],
    length_px: float,
    thickness_px: float,
    out_stride: int,
) -> None:
    """Update output-resolution GT maps and append per-line metadata."""
    h_out, w_out = line_kernel.shape
    angle_rad = math.radians(angle_deg)
    c2t, s2t = encode_orientation(angle_rad)

    cx_out = center_xy[0] / float(out_stride)
    cy_out = center_xy[1] / float(out_stride)
    len_out = length_px / float(out_stride)
    thk_out = thickness_px / float(out_stride)

    kern = rasterize_line_kernel(
        h_out,
        w_out,
        center_xy=(cx_out, cy_out),
        length=len_out,
        thickness=thk_out,
        angle_rad=angle_rad,
        shrink_thickness=0.45,
        shrink_length=0.92,
    )
    support = rasterize_line_kernel(
        h_out,
        w_out,
        center_xy=(cx_out, cy_out),
        length=len_out,
        thickness=thk_out,
        angle_rad=angle_rad,
        shrink_thickness=0.95,
        shrink_length=0.98,
    )
    support_bool = (support > 0.5) | (kern > 0.5)
    line_kernel[kern > 0.5] = 1.0
    cos_2theta[support_bool] = c2t
    sin_2theta[support_bool] = s2t
    orient_mask[support_bool] = 1.0

    size_wh = (thickness_px, length_px) if is_vertical else (length_px, thickness_px)
    lines_meta.append(
        {
            "text": text,
            "angle_deg": float(angle_deg),
            "is_vertical": bool(is_vertical),
            "font_px": int(font_px),
            "center_xy": (float(center_xy[0]), float(center_xy[1])),
            "size_wh": (float(size_wh[0]), float(size_wh[1])),
        }
    )


def generate_sample(
    rng: np.random.Generator,
    cfg: SynthConfig | None = None,
    fonts: list[str] | None = None,
) -> DetSample:
    """Generate a single synthetic VN/game/sign detection sample with exact GT."""
    cfg = SynthConfig() if cfg is None else cfg
    w, h = int(cfg.width), int(cfg.height)
    stride = max(1, int(cfg.out_stride))
    h_out = max(1, h // stride)
    w_out = max(1, w // stride)

    canvas = _make_background(rng, w, h)
    core_canvas = Image.new("L", (w, h), 0)
    line_kernel = np.zeros((h_out, w_out), dtype=np.float32)
    cos_2theta = np.zeros((h_out, w_out), dtype=np.float32)
    sin_2theta = np.zeros((h_out, w_out), dtype=np.float32)
    orient_mask = np.zeros((h_out, w_out), dtype=np.float32)
    lines_meta: list[dict[str, Any]] = []

    is_hard_neg_only = float(rng.random()) < cfg.p_hard_neg_only
    if is_hard_neg_only:
        if cfg.p_anime_textures > 0.0:
            _draw_anime_manga_distractors(canvas, rng, w, h, min_items=2, max_items=4)
        if cfg.p_ui_chrome > 0.0:
            _draw_ui_chrome_distractors(canvas, rng, w, h, min_items=2, max_items=4)
    else:
        if float(rng.random()) < cfg.p_anime_textures:
            _draw_anime_manga_distractors(canvas, rng, w, h, min_items=1, max_items=2)
        if float(rng.random()) < cfg.p_ui_chrome:
            _draw_ui_chrome_distractors(canvas, rng, w, h, min_items=1, max_items=2)
        font_path = _pick_font_path(rng, fonts)
        r_mode = float(rng.random())
        use_vertical = r_mode < cfg.p_vertical
        use_tilted = (not use_vertical) and (r_mode < cfg.p_vertical + cfg.p_tilted)

        if use_vertical:
            n_cols = int(rng.integers(1, 4))
            font_px = int(rng.integers(cfg.min_font_px, min(cfg.max_font_px, 26) + 1))
            font = _load_font(font_path, font_px)
            col_gap = max(font_px + 6, int(round(font_px * float(rng.uniform(1.35, 1.75)))))
            start_x = float(rng.uniform(w * 0.62, w * 0.88))
            top_y = float(rng.uniform(h * 0.08, h * 0.18))
            max_chars = max(3, int((h * 0.72) // max(1, int(font_px * 1.05))))
            fill_rgb, outline_rgb, outline_px, shadow_offset = _pick_text_style(rng)

            for i in range(n_cols):
                cx = start_x - i * col_gap
                if cx < font_px:
                    break
                text = _sample_text(rng, min_len=3, max_len=max(3, min(10, max_chars)))
                styled, core, col_w, col_h = _render_vertical_line_layers(
                    text, font, font_px, fill_rgb, outline_rgb, outline_px, shadow_offset
                )
                cy = top_y + col_h / 2.0
                if cy + col_h / 2.0 > h - 4:
                    cy = max(col_h / 2.0 + 4, h - 4 - col_h / 2.0)
                _paste_line(canvas, core_canvas, styled, core, (cx, cy), angle_deg=0.0)
                _record_line_targets(
                    line_kernel,
                    cos_2theta,
                    sin_2theta,
                    orient_mask,
                    lines_meta,
                    text=text,
                    angle_deg=90.0,
                    is_vertical=True,
                    font_px=font_px,
                    center_xy=(cx, cy),
                    length_px=col_h,
                    thickness_px=col_w,
                    out_stride=stride,
                )

        elif use_tilted:
            n_lines = int(rng.integers(1, 3))
            font_px = int(rng.integers(cfg.min_font_px, min(cfg.max_font_px, 30) + 1))
            font = _load_font(font_path, font_px)
            sign = -1.0 if float(rng.random()) < 0.5 else 1.0
            angle_deg = sign * float(rng.uniform(5.0, max(6.0, cfg.max_tilt_deg)))
            angle_rad = math.radians(angle_deg)
            fill_rgb, outline_rgb, outline_px, shadow_offset = _pick_text_style(rng)

            base_cx = float(rng.uniform(w * 0.35, w * 0.65))
            base_cy = float(rng.uniform(h * 0.30, h * 0.65))
            line_gap = max(font_px + 6, int(round(font_px * float(rng.uniform(1.35, 1.75)))))
            vx, vy = -math.sin(angle_rad), math.cos(angle_rad)

            for i in range(n_lines):
                offset = (i - 0.5 * (n_lines - 1)) * line_gap
                cx = base_cx + offset * vx
                cy = base_cy + offset * vy
                text = _sample_text(rng, min_len=4, max_len=10)
                styled, core, tw, th = _render_horizontal_line_layers(
                    text, font, fill_rgb, outline_rgb, outline_px, shadow_offset
                )
                _paste_line(canvas, core_canvas, styled, core, (cx, cy), angle_deg=angle_deg)
                _record_line_targets(
                    line_kernel,
                    cos_2theta,
                    sin_2theta,
                    orient_mask,
                    lines_meta,
                    text=text,
                    angle_deg=angle_deg,
                    is_vertical=False,
                    font_px=font_px,
                    center_xy=(cx, cy),
                    length_px=tw,
                    thickness_px=th,
                    out_stride=stride,
                )

        else:
            # Horizontal VN / game / sign scene (1-3 lines)
            use_vn_box = float(rng.random()) < cfg.p_vn_box
            n_lines = int(rng.integers(2, 4)) if use_vn_box else int(rng.integers(1, 4))
            max_px = min(cfg.max_font_px, 22 if use_vn_box else cfg.max_font_px)
            font_px = int(rng.integers(cfg.min_font_px, max(cfg.min_font_px, max_px) + 1))
            font = _load_font(font_path, font_px)
            line_gap = max(font_px + 4, int(round(font_px * float(rng.uniform(1.25, 1.55)))))

            if use_vn_box:
                box_h = min(h - 28, max(line_gap * n_lines + 16, int(h * 0.36)))
                box_y0 = h - box_h - int(rng.integers(4, 10))
                box_x0 = int(rng.integers(6, 16))
                box_x1 = w - box_x0
                box_y1 = box_y0 + box_h
                _draw_vn_box(canvas, rng, (box_x0, box_y0, box_x1, box_y1))

                if float(rng.random()) < cfg.p_nameplate and box_y0 > font_px + 12:
                    name = _JP_NAMES[int(rng.integers(0, len(_JP_NAMES)))]
                    np_px = max(cfg.min_font_px, min(font_px + 2, 22))
                    np_font = _load_font(font_path, np_px)
                    np_fill, np_out, np_ow, np_sh = _pick_text_style(rng, is_nameplate=True)
                    styled, core, tw, th = _render_horizontal_line_layers(
                        name, np_font, np_fill, np_out, np_ow, np_sh
                    )
                    np_box_w = int(tw + 16)
                    np_box_h = int(th + 8)
                    np_x0 = box_x0 + 6
                    np_y0 = max(2, box_y0 - np_box_h - 2)
                    _draw_vn_box(canvas, rng, (np_x0, np_y0, np_x0 + np_box_w, np_y0 + np_box_h))
                    np_cx = np_x0 + np_box_w / 2.0
                    np_cy = np_y0 + np_box_h / 2.0
                    _paste_line(canvas, core_canvas, styled, core, (np_cx, np_cy), angle_deg=0.0)
                    _record_line_targets(
                        line_kernel,
                        cos_2theta,
                        sin_2theta,
                        orient_mask,
                        lines_meta,
                        text=name,
                        angle_deg=0.0,
                        is_vertical=False,
                        font_px=np_px,
                        center_xy=(np_cx, np_cy),
                        length_px=tw,
                        thickness_px=th,
                        out_stride=stride,
                    )

                text_x0 = box_x0 + 10
                text_y0 = box_y0 + 10
                max_w = max(40, (box_x1 - box_x0) - 20)
            else:
                text_x0 = int(rng.uniform(w * 0.06, w * 0.22))
                total_h = line_gap * n_lines
                text_y0 = int(rng.uniform(8, max(9, h - total_h - 8)))
                max_w = max(40, w - text_x0 - 10)

            fill_rgb, outline_rgb, outline_px, shadow_offset = _pick_text_style(rng)
            furi_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            max_chars = max(4, int(max_w // max(1, font_px)))
            for i in range(n_lines):
                cy = text_y0 + i * line_gap + font_px / 2.0
                if cy + font_px / 2.0 > h - 3:
                    break
                text = _sample_text(rng, min_len=4, max_len=max(4, min(16, max_chars)))
                styled, core, tw, th = _render_horizontal_line_layers(
                    text, font, fill_rgb, outline_rgb, outline_px, shadow_offset
                )
                cx = min(w - tw / 2.0 - 4, text_x0 + tw / 2.0)
                cx = max(tw / 2.0 + 4, cx)
                _paste_line(canvas, core_canvas, styled, core, (cx, cy), angle_deg=0.0)
                if cfg.p_furigana > 0.0 and float(furi_rng.random()) < cfg.p_furigana:
                    _draw_furigana_above_line(
                        canvas,
                        furi_rng,
                        text=text,
                        font=font,
                        font_path=font_path,
                        font_px=font_px,
                        center_xy=(cx, cy),
                        tw=tw,
                        th=th,
                        fill_rgb=fill_rgb,
                        outline_rgb=outline_rgb,
                        outline_px=outline_px,
                        shadow_offset=shadow_offset,
                    )
                _record_line_targets(
                    line_kernel,
                    cos_2theta,
                    sin_2theta,
                    orient_mask,
                    lines_meta,
                    text=text,
                    angle_deg=0.0,
                    is_vertical=False,
                    font_px=font_px,
                    center_xy=(cx, cy),
                    length_px=tw,
                    thickness_px=th,
                    out_stride=stride,
                )

    rgb_img = canvas.convert("RGB")
    if float(rng.random()) < 0.25:
        rgb_img = rgb_img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8))))
    img_arr = np.asarray(rgb_img, dtype=np.float32)
    if float(rng.random()) < 0.5:
        noise_std = float(rng.uniform(1.5, 5.0))
        img_arr = img_arr + rng.normal(0.0, noise_std, size=img_arr.shape).astype(np.float32)
    image = np.clip(np.rint(img_arr), 0, 255).astype(np.uint8)

    if stride == 1:
        text_mask_img = core_canvas
    else:
        text_mask_img = core_canvas.resize((w_out, h_out), Image.Resampling.BILINEAR)
    text_mask = np.clip(np.asarray(text_mask_img, dtype=np.float32) / 255.0, 0.0, 1.0)

    return DetSample(
        image=image,
        text_mask=text_mask,
        line_kernel=line_kernel,
        cos_2theta=cos_2theta,
        sin_2theta=sin_2theta,
        orient_mask=orient_mask,
        lines=lines_meta,
    )


class SynthDetDataset:
    """Deterministic indexed dataset of synthetic detection samples."""

    def __init__(
        self,
        length: int = 1000,
        cfg: SynthConfig | None = None,
        base_seed: int = 0,
        fonts: list[str] | None = None,
    ) -> None:
        self.length = int(length)
        self.cfg = SynthConfig() if cfg is None else cfg
        self.base_seed = int(base_seed)
        self.fonts = fonts

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> DetSample:
        if idx < 0:
            idx += self.length
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Index {idx} out of range for dataset of length {self.length}")
        rng = np.random.default_rng(self.base_seed + idx)
        return generate_sample(rng, cfg=self.cfg, fonts=self.fonts)
