import math
import zlib
from typing import NamedTuple

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from .classes import CLASSES, INDEX
from .config import CELL

# Corpus cells measure 1.154 em tall: 30 px at 26 px, 60 at 52.
CELL_ASPECT = 1.154
# Ideographic em box ascent of the Noto and IPA families.
EM_ASCENT = 0.88
SIZE_RANGE = (11, 76)
VARIANTS = {"train": 2, "heldout": 4}

# Real light-on-dark cells are 233 outlined-line cells with
# ground 16 and ink up to 255. Real dark-on-light cells have
# ink 16 (0 in the smoke slice) and ground 255.
# The ranges bracket those values.
INVERT_P = 0.30
DARK_LEVEL = (0, 40)
LIGHT_LEVEL = (215, 255)
# The corpus outlined line has a 1 px text-stroke at 26 px in the
# ground colour. Half of it erodes the ink: 0.5 / 26 em per side.
# Measured ink area of outlined cells is 0.48 of the plain cells.
CORPUS_ERODE_EM = 0.5 / 26
# Erosion scale for inverted cells, in units of the corpus value.
ERODE_SCALE = (0.0, 1.5)
# Thin faces would lose their whole glyph. Halve the erosion until
# this share of the ink area stays. Give up after the last halving.
ERODE_KEEP = 0.35
ERODE_HALVINGS = 4


class Look(NamedTuple):
    inverted: bool
    dark: int
    light: int
    erode_em: float


def resize_cell(img):
    return img.resize((CELL, CELL), Image.BILINEAR)


def draw_look(rng):
    inverted = bool(rng.random() < INVERT_P)
    dark = int(rng.integers(DARK_LEVEL[0], DARK_LEVEL[1] + 1))
    light = int(rng.integers(LIGHT_LEVEL[0], LIGHT_LEVEL[1] + 1))
    scale = float(rng.uniform(*ERODE_SCALE))
    return Look(inverted, dark, light, scale * CORPUS_ERODE_EM if inverted else 0.0)


def erode(mask, font, ch, size, x, y, erode_em):
    area = np.asarray(mask, dtype=np.int64).sum()
    for _ in range(ERODE_HALVINGS):
        out = mask.copy()
        # The ring is the stroke band centred on the outline.
        # Painting it with ink 0 removes the inner half of the band.
        ring, off = font.getmask2(
            ch, "L", stroke_width=erode_em * size, anchor="ls",
            start=(math.modf(x)[0], math.modf(y)[0]),
        )
        ImageDraw.Draw(out).draw.draw_bitmap((int(x) + off[0], int(y) + off[1]), ring, 0)
        if np.asarray(out, dtype=np.int64).sum() >= ERODE_KEEP * area:
            return out
        erode_em /= 2
    return mask


def render_cell(font, ch, size, fx, fy, dy, look):
    w = font.getlength(ch)
    h = CELL_ASPECT * size
    mask = Image.new("L", (max(1, math.ceil(fx + w)), max(1, math.ceil(fy + h))), 0)
    x = fx
    y = fy + (h - size) / 2 + EM_ASCENT * size + dy
    draw = ImageDraw.Draw(mask)
    draw.text((x, y), ch, font=font, fill=255, anchor="ls")
    if look.erode_em > 0:
        mask = erode(mask, font, ch, size, x, y, look.erode_em)
    ink, ground = (look.light, look.dark) if look.inverted else (look.dark, look.light)
    lut = [round(ground + (ink - ground) * a / 255) for a in range(256)]
    return resize_cell(mask.point(lut))


def border_darker_than_centre(x):
    a = x.astype(np.float64)
    border = np.concatenate([a[:, 0, :], a[:, -1, :], a[:, :, 0], a[:, :, -1]], axis=1)
    lo, hi = CELL // 4, CELL - CELL // 4
    centre = a[:, lo:hi, lo:hi].reshape(len(a), -1)
    return border.mean(axis=1) < centre.mean(axis=1)


def render_font(font_rec):
    face = TTFont(font_rec["path"], fontNumber=font_rec["index"], lazy=True)
    cmap = face.getBestCmap()
    face.close()
    covered = [c for c in CLASSES if ord(c) in cmap]
    seed = zlib.crc32(font_rec["id"].encode())
    rng = np.random.default_rng(seed)
    # Own stream: appearance never shifts the geometry draws.
    look_rng = np.random.default_rng([seed, 1])
    lo, hi = np.log(SIZE_RANGE[0]), np.log(SIZE_RANGE[1])
    k = VARIANTS[font_rec["split"]]
    fonts = {}
    xs, ys, inv = [], [], []
    for ch in covered:
        for _ in range(k):
            size = int(round(np.exp(rng.uniform(lo, hi))))
            fx, fy = rng.uniform(0, 1, 2)
            dy = float(np.clip(rng.normal(0, 0.02 * size), -0.06 * size, 0.06 * size))
            look = draw_look(look_rng)
            if size not in fonts:
                fonts[size] = ImageFont.truetype(font_rec["path"], size, index=font_rec["index"])
            xs.append(np.asarray(render_cell(fonts[size], ch, size, fx, fy, dy, look), dtype=np.uint8))
            ys.append(INDEX[ch])
            inv.append(look.inverted)
    return (
        font_rec["id"],
        np.stack(xs),
        np.asarray(ys, dtype=np.int32),
        np.asarray(inv, dtype=np.uint8),
    )
