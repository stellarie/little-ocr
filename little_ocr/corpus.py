import hashlib
import json
import math
import re
import subprocess

import numpy as np
from PIL import Image

from . import classes
from .config import CORPUS_DIR, CORPUS_HTML, CHIBIPOP, REAL_DIR
from .render import border_darker_than_centre, resize_cell

# Box covers the whole float cell: floor the origin, ceil the far edge.
CUT_RULE = (
    "x0=floor(x), y0=floor(y), x1=ceil(x+w), y1=ceil(y+h), "
    "clamped to the image; no division by scale"
)


def cut_box(ch, size):
    x0 = max(0, math.floor(ch["x"]))
    y0 = max(0, math.floor(ch["y"]))
    x1 = min(size[0], math.ceil(ch["x"] + ch["w"]))
    y1 = min(size[1], math.ceil(ch["y"] + ch["h"]))
    assert x1 > x0 and y1 > y0, (ch, size)
    return x0, y0, x1, y1


def per_class_counts(y):
    out = {}
    for label in y:
        c = classes.CLASSES[label]
        out[c] = out.get(c, 0) + 1
    return out


def dedup_index(x, y):
    seen = {}
    keep, mult = [], []
    for i in range(len(y)):
        key = (int(y[i]), x[i].tobytes())
        if key in seen:
            mult[seen[key]] += 1
        else:
            seen[key] = len(keep)
            keep.append(i)
            mult.append(1)
    distinct_bytes = len({c.tobytes() for c in x})
    return np.asarray(keep, dtype=np.int32), np.asarray(mult, dtype=np.int16), distinct_bytes


def _median_border(x):
    border = np.concatenate([x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]], axis=1)
    return np.median(border, axis=1)


def _font_stack():
    text = CORPUS_HTML.read_text("utf-8")
    m = re.search(r"\.blk \{[^}]*?font-family:\s*([^;]+);", text, re.S)
    return m.group(1).strip() if m else None


def _git_head():
    out = subprocess.run(
        ["git", "-C", str(CHIBIPOP), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return out.stdout.strip() or None


def build_real():
    classes.assert_corpus_covered()
    src = CORPUS_DIR / "manifest.json"
    crops = json.loads(src.read_text("utf-8"))["crops"]
    xs, ys, crop_ids = [], [], []
    crop_table = []
    modes = {}
    inv_flags = []
    for ci, crop in enumerate(crops):
        im = Image.open(CORPUS_DIR / crop["file"])
        modes[im.mode] = modes.get(im.mode, 0) + 1
        grey = im.convert("L")
        assert grey.size == (crop["w"], crop["h"]), (crop["id"], grey.size)
        background = int(np.bincount(np.asarray(grey).ravel(), minlength=256).argmax())
        for ch in crop["chars"]:
            cell = grey.crop(cut_box(ch, grey.size))
            xs.append(np.asarray(resize_cell(cell), dtype=np.uint8))
            ys.append(classes.INDEX[ch["c"]])
            crop_ids.append(ci)
            inv_flags.append(background < 128)
        crop_table.append({
            "id": crop["id"], "file": crop["file"], "base": crop["base"],
            "slice": crop["slice"], "scale": crop["scale"],
            "masked": crop["mask"] is not None, "samples": len(crop["chars"]),
            "background": background,
        })
    x = np.stack(xs)
    y = np.asarray(ys, dtype=np.int32)
    crop_arr = np.asarray(crop_ids, dtype=np.int16)
    inv = np.asarray(inv_flags, dtype=np.uint8)
    keep, mult, distinct_bytes = dedup_index(x, y)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(REAL_DIR / "real.x.npy", x)
    np.save(REAL_DIR / "real.y.npy", y)
    np.save(REAL_DIR / "real.crop.npy", crop_arr)
    np.save(REAL_DIR / "real.inv.npy", inv)
    np.save(REAL_DIR / "real.dedup_index.npy", keep)
    np.save(REAL_DIR / "real.dedup_count.npy", mult)

    counts = per_class_counts(y)
    distinct = per_class_counts(y[keep])
    dvals = sorted(distinct.values())
    flagged = border_darker_than_centre(x)
    inv_bool = inv.astype(bool)
    med_border = _median_border(x) < 128
    manifest = {
        "name": "real",
        "cell": x.shape[1],
        "classes_sha256": classes.CLASSES_SHA256,
        "classes": len(counts),
        "samples": int(len(y)),
        "cut_rule": CUT_RULE,
        "resize": "PIL BILINEAR to 32x32 after convert('L'); shared with synthetic",
        "source": {
            "manifest": str(src),
            "manifest_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "chibipop_head": _git_head(),
            "html": str(CORPUS_HTML),
            "font_family_stack": _font_stack(),
            "resolved_face": "not recorded by the corpus",
        },
        "png_modes": modes,
        "samples_distinct": int(len(keep)),
        "distinct_per_class": {
            "min": int(dvals[0]), "median": float(np.median(dvals)), "max": int(dvals[-1]),
        },
        "dedup": {
            "key": "(label, exact bytes of the 32x32 cell)",
            "rule": "first occurrence in full-set order is kept",
            "index": "real.dedup_index.npy: int32 rows of the full set",
            "count": "real.dedup_count.npy: int16 copies of each kept row in the full set",
            "distinct_by_bytes_only": int(distinct_bytes),
            "label_conflicts": int(len(keep) - distinct_bytes),
            "max_copies": int(mult.max()),
        },
        "polarity": {
            "rule": "inverted when the modal grey of the whole crop is below 128",
            "inverted_cells": int(inv_bool.sum()),
            "inverted_distinct": int(inv_bool[keep].sum()),
            "inverted_bases": sorted({c["base"] for c in crop_table if c["background"] < 128}),
            "inverted_ground_levels": sorted({c["background"] for c in crop_table if c["background"] < 128}),
            "border_darker_than_centre": int(flagged.sum()),
            "border_darker_but_not_inverted": int((flagged & ~inv_bool).sum()),
            "inverted_but_not_border_darker": int((~flagged & inv_bool).sum()),
            "median_border_below_128": int(med_border.sum()),
            "median_border_below_128_but_not_inverted": int((med_border & ~inv_bool).sum()),
        },
        "shards": [{
            "x": "real.x.npy", "y": "real.y.npy", "crop": "real.crop.npy",
            "inv": "real.inv.npy", "n": int(len(y)),
        }],
        "crops": crop_table,
        "per_class": dict(sorted(counts.items(), key=lambda kv: classes.INDEX[kv[0]])),
        "per_class_distinct": dict(sorted(distinct.items(), key=lambda kv: classes.INDEX[kv[0]])),
    }
    (REAL_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8"
    )
    return manifest
