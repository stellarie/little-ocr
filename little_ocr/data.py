import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import PIL

from . import classes, corpus, fonts, render
from .config import REAL_DIR, SYNTH_DIR

MIN_PER_CLASS = 8


def _shard_name(font_id):
    return font_id.replace("#", "-")


def build_synthetic(jobs):
    classes.assert_corpus_covered()
    recs, skipped = fonts.enumerate_fonts()
    fonts.check_split(recs)
    for split in ("train", "heldout"):
        (SYNTH_DIR / split).mkdir(parents=True, exist_ok=True)
    by_id = {f["id"]: f for f in recs}
    start = time.time()
    with mp.get_context("spawn").Pool(jobs) as pool:
        results = pool.map(render.render_font, recs, chunksize=1)

    counts = {c: {"train": 0, "heldout": 0} for c in classes.CLASSES}
    inv_counts = {c: {"train": 0, "heldout": 0} for c in classes.CLASSES}
    blank = 0
    shards = []
    pol = {s: {"n": 0, "inverted": 0, "flagged": 0, "flagged_inverted": 0} for s in ("train", "heldout")}
    for font_id, x, y, inv in results:
        rec = by_id[font_id]
        name = _shard_name(font_id)
        np.save(SYNTH_DIR / rec["split"] / f"{name}.x.npy", x)
        np.save(SYNTH_DIR / rec["split"] / f"{name}.y.npy", y)
        np.save(SYNTH_DIR / rec["split"] / f"{name}.inv.npy", inv)
        flat = x.reshape(len(x), -1)
        blank += int((flat.max(axis=1) == flat.min(axis=1)).sum())
        flagged = render.border_darker_than_centre(x)
        p = pol[rec["split"]]
        p["n"] += int(len(y))
        p["inverted"] += int(inv.sum())
        p["flagged"] += int(flagged.sum())
        p["flagged_inverted"] += int((flagged & (inv == 1)).sum())
        for label, n in zip(*np.unique(y, return_counts=True)):
            counts[classes.CLASSES[label]][rec["split"]] += int(n)
        for label, n in zip(*np.unique(y[inv == 1], return_counts=True)):
            inv_counts[classes.CLASSES[label]][rec["split"]] += int(n)
        rec["samples"] = int(len(y))
        rec["classes_covered"] = int(len(np.unique(y)))
        shards.append({
            "font": font_id, "split": rec["split"], "n": int(len(y)),
            "x": f"{rec['split']}/{name}.x.npy", "y": f"{rec['split']}/{name}.y.npy",
            "inv": f"{rec['split']}/{name}.inv.npy",
        })

    manifest = {
        "name": "synthetic",
        "cell": render.CELL,
        "classes_sha256": classes.CLASSES_SHA256,
        "classes": sum(1 for v in counts.values() if v["train"] + v["heldout"] > 0),
        "samples": sum(s["n"] for s in shards),
        "renderer": {
            "library": "Pillow/FreeType",
            "cell_aspect": render.CELL_ASPECT,
            "em_ascent": render.EM_ASCENT,
            "size_range_px": list(render.SIZE_RANGE),
            "variants_per_class_per_font": render.VARIANTS,
            "variation": [
                "font", "size", "subpixel offset", "baseline jitter",
                "polarity", "ink and ground level", "ink erosion on inverted cells",
            ],
            "pillow": PIL.__version__,
        },
        "appearance": {
            "seed": "crc32(font id) for geometry; [crc32(font id), 1] for appearance",
            "polarity_rule": "per-sample Bernoulli, same rate in both splits",
            "polarity_target": render.INVERT_P,
            "normal": "dark ink on light ground",
            "inverted": "light ink on dark ground; shard array .inv.npy is 1",
            "dark_level": f"uniform int {list(render.DARK_LEVEL)}",
            "light_level": f"uniform int {list(render.LIGHT_LEVEL)}",
            "matched_to": (
                "real inverted cells are the 233 outlined-line cells: ground 16, "
                "ink up to 255, ink area 0.48 of the plain cells because the "
                "1 px text-stroke in the ground colour erodes the ink. Real "
                "normal cells: ink 16 (0 in smoke), ground 255."
            ),
            "erosion": (
                "inverted cells only: the inner half of a stroke band centred "
                "on the outline is painted in the ground colour; "
                f"width = scale * {render.CORPUS_ERODE_EM:.5f} em per side, "
                f"scale uniform in {list(render.ERODE_SCALE)}; scale 1 is the corpus; "
                f"halved up to {render.ERODE_HALVINGS} times until {render.ERODE_KEEP:.0%} "
                "of the ink area stays, then dropped"
            ),
            "not_applied": ["blur", "rotation", "noise", "load-time inversion or normalisation"],
            "achieved": {
                s: {
                    "samples": v["n"],
                    "inverted": v["inverted"],
                    "inverted_fraction": v["inverted"] / v["n"],
                    "border_darker_than_centre": v["flagged"],
                    "border_darker_fraction": v["flagged"] / v["n"],
                    "border_darker_and_inverted": v["flagged_inverted"],
                }
                for s, v in pol.items()
            },
            "min_inverted_per_class": {
                s: min(v[s] for v in inv_counts.values()) for s in ("train", "heldout")
            },
            "heldout_classes_without_inverted": sum(1 for v in inv_counts.values() if v["heldout"] == 0),
        },
        "splits": {
            s: {
                "fonts": sum(1 for f in recs if f["split"] == s),
                "lineages": sorted({f["lineage"] for f in recs if f["split"] == s}),
                "samples": sum(x["n"] for x in shards if x["split"] == s),
            }
            for s in ("train", "heldout")
        },
        "fonts": recs,
        "fonts_skipped": skipped,
        "blank_cells_diagnostic": blank,
        "shards": shards,
        "per_class": counts,
        "per_class_inverted": inv_counts,
        "build_seconds": round(time.time() - start, 1),
    }
    (SYNTH_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8"
    )
    return manifest


def _load(path):
    return json.loads(path.read_text("utf-8"))


def _verify_shards(root, shards, n_expected, cell):
    total = 0
    for s in shards:
        x = np.load(root / s["x"], mmap_mode="r")
        y = np.load(root / s["y"], mmap_mode="r")
        if "inv" in s:
            inv = np.load(root / s["inv"], mmap_mode="r")
            assert inv.dtype == np.uint8 and inv.shape == (s["n"],), (s, inv.shape)
            assert set(np.unique(inv)) <= {0, 1}, s
        assert x.dtype == np.uint8 and x.shape == (s["n"], cell, cell), (s, x.shape)
        assert y.dtype == np.int32 and y.shape == (s["n"],), (s, y.shape)
        total += s["n"]
    assert total == n_expected, (total, n_expected)


def _rarest(counts, total_of, n=10):
    items = sorted(counts.items(), key=lambda kv: (total_of(kv[1]), classes.INDEX[kv[0]]))
    return items[:n]


def report():
    problems = []

    syn = _load(SYNTH_DIR / "manifest.json")
    print("== synthetic ==")
    print(f"classes: {syn['classes']}  (class list: {len(classes.CLASSES)})")
    print(f"samples: {syn['samples']}  cell: {syn['cell']}x{syn['cell']}")
    for s, v in syn["splits"].items():
        print(f"split {s}: {v['fonts']} fonts, {v['samples']} samples, lineages {v['lineages']}")
    print(f"renderer: {syn['renderer']['library']}, variants {syn['renderer']['variants_per_class_per_font']}")
    print(f"blank cells (diagnostic, not used for coverage): {syn['blank_cells_diagnostic']}")
    ap = syn["appearance"]
    print(f"polarity: target {ap['polarity_target']}, per-sample Bernoulli, same rate in both splits")
    for s, v in ap["achieved"].items():
        print(
            f"  {s:7} inverted {v['inverted']}/{v['samples']} = {v['inverted_fraction']:.4f}  "
            f"border<centre {v['border_darker_than_centre']} = {v['border_darker_fraction']:.4f}  "
            f"(of which inverted {v['border_darker_and_inverted']})"
        )
    print(f"  min inverted samples per class: {ap['min_inverted_per_class']}")
    print(f"  classes with no inverted held-out sample: {ap['heldout_classes_without_inverted']}")
    print(f"  levels: dark {ap['dark_level']}, light {ap['light_level']}")
    print(f"  matched to: {ap['matched_to']}")
    print(f"  erosion: {ap['erosion']}")
    print(f"fonts skipped: {syn['fonts_skipped']}")
    print("fonts:")
    for f in syn["fonts"]:
        print(
            f"  [{f['split']:7}] {f['lineage']:9} {f['family']:22} {f['style']:11} "
            f"{f['id']:32} classes={f['classes_covered']:5} n={f['samples']:6}  {f['version']}"
        )
    tr = {f["lineage"] for f in syn["fonts"] if f["split"] == "train"}
    ho = {f["lineage"] for f in syn["fonts"] if f["split"] == "heldout"}
    tr_ids = {f["id"] for f in syn["fonts"] if f["split"] == "train"}
    ho_ids = {f["id"] for f in syn["fonts"] if f["split"] == "heldout"}
    print(f"lineages in both splits: {sorted(tr & ho)}  fonts in both splits: {sorted(tr_ids & ho_ids)}")
    if tr & ho or tr_ids & ho_ids:
        problems.append("a font or lineage appears in both splits")
    pc = syn["per_class"]
    totals = {c: v["train"] + v["heldout"] for c, v in pc.items()}
    print(f"samples per class: min {min(totals.values())}  max {max(totals.values())}")
    print(f"classes with no held-out sample: {sum(1 for v in pc.values() if v['heldout'] == 0)}")
    print(f"classes with no train sample: {sum(1 for v in pc.values() if v['train'] == 0)}")
    print("10 rarest classes (char, train, heldout):")
    for c, v in _rarest(pc, lambda v: v["train"] + v["heldout"]):
        print(f"  {c} U+{ord(c):04X} {classes.GROUP[c]:8} train={v['train']} heldout={v['heldout']}")
    for s, v in ap["achieved"].items():
        if not 0.25 <= v["inverted_fraction"] <= 0.35:
            problems.append(f"{s} inverted fraction {v['inverted_fraction']:.4f} outside 0.25 to 0.35")
    if ap["min_inverted_per_class"]["train"] < 1:
        problems.append("a class has no inverted train sample")
    if min(totals.values()) < MIN_PER_CLASS:
        problems.append(f"a synthetic class has fewer than {MIN_PER_CLASS} samples")
    if syn["classes_sha256"] != classes.CLASSES_SHA256:
        problems.append("synthetic manifest class list differs from classes.py")
    _verify_shards(SYNTH_DIR, syn["shards"], syn["samples"], syn["cell"])
    print("synthetic shards: shapes and dtypes verified")

    real = _load(REAL_DIR / "manifest.json")
    print("\n== real ==")
    print(f"classes: {real['classes']}")
    print(f"samples: {real['samples']} full, {real['samples_distinct']} distinct  cell: {real['cell']}x{real['cell']}")
    print(f"cut rule: {real['cut_rule']}")
    print(f"resize: {real['resize']}")
    src = real["source"]
    print(f"source: {src['manifest']}")
    print(f"  chibipop HEAD {src['chibipop_head']}  manifest sha256 {src['manifest_sha256'][:16]}")
    print(f"  html font stack: {src['font_family_stack']}  ({src['resolved_face']})")
    print(f"  png modes: {real['png_modes']}")
    pr = real["polarity"]
    print(f"  inverted cells (crop background < 128): {pr['inverted_cells']} full, {pr['inverted_distinct']} distinct")
    print(f"    from bases {pr['inverted_bases']} at ground levels {pr['inverted_ground_levels']}")
    print(
        f"    border<centre test flags {pr['border_darker_than_centre']}, "
        f"of which {pr['border_darker_but_not_inverted']} are not inverted; "
        f"{pr['inverted_but_not_border_darker']} inverted cells are missed"
    )
    print(
        f"    median border < 128 flags {pr['median_border_below_128']}, "
        f"of which {pr['median_border_below_128_but_not_inverted']} are not inverted"
    )
    sl = {}
    for c in real["crops"]:
        key = (c["slice"], c["scale"])
        sl[key] = sl.get(key, 0) + c["samples"]
    print("  samples by (slice, scale): " + ", ".join(f"{k[0]}@{k[1]}x={v}" for k, v in sorted(sl.items())))
    print("fonts: none chosen by this project; the corpus supplies the pixels")
    print("split: none; the whole set is evaluation data")
    rc = real["per_class"]
    rd = real["per_class_distinct"]
    dd = real["dedup"]
    dpc = real["distinct_per_class"]
    print(f"full set: {real['samples']} samples, {real['classes']} classes")
    print(f"  samples per class: min {min(rc.values())}  median {float(np.median(list(rc.values())))}  max {max(rc.values())}")
    print(f"distinct set: {real['samples_distinct']} samples, {len(rd)} classes  ({real['samples_distinct'] / real['samples']:.1%} of full)")
    print(f"  key: {dd['key']}; {dd['rule']}")
    print(f"  distinct by bytes only: {dd['distinct_by_bytes_only']}; same bytes under another label: {dd['label_conflicts']}")
    print(f"  distinct cells per class: min {dpc['min']}  median {dpc['median']}  max {dpc['max']}")
    print(f"  most copies of one cell in the full set: {dd['max_copies']}")
    print("10 rarest classes, full (char, count):")
    for c, n in _rarest(rc, lambda n: n):
        print(f"  {c} U+{ord(c):04X} {classes.GROUP[c]:8} n={n}")
    print("10 rarest classes, distinct (char, distinct, full):")
    for c, n in _rarest(rd, lambda n: n):
        print(f"  {c} U+{ord(c):04X} {classes.GROUP[c]:8} distinct={n} full={rc[c]}")
    if (real["classes"], real["samples"]) != (77, 1854):
        problems.append(f"real set is {real['classes']} classes / {real['samples']} samples, not 77 / 1854")
    if real["classes_sha256"] != classes.CLASSES_SHA256:
        problems.append("real manifest class list differs from classes.py")
    _verify_shards(REAL_DIR, real["shards"], real["samples"], real["cell"])
    keep = np.load(REAL_DIR / "real.dedup_index.npy")
    mult = np.load(REAL_DIR / "real.dedup_count.npy")
    if keep.dtype != np.int32 or len(keep) != real["samples_distinct"] or len(np.unique(keep)) != len(keep):
        problems.append("dedup index is malformed")
    if int(mult.sum()) != real["samples"] or keep.max() >= real["samples"]:
        problems.append("dedup counts do not add up to the full set")
    print("real dedup index: verified")
    print("real shards: shapes and dtypes verified")
    print(f"corpus characters all in class list: {classes.assert_corpus_covered()} of 77")

    print()
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("report: ok")
    return 0


def main():
    ap = argparse.ArgumentParser(prog="little_ocr.data")
    ap.add_argument("--build", choices=["all", "synthetic", "real"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    if not args.build and not args.report:
        ap.error("pass --build or --report")
    if args.build in ("all", "real"):
        corpus.build_real()
        print("real: built")
    if args.build in ("all", "synthetic"):
        m = build_synthetic(args.jobs)
        print(f"synthetic: built {m['samples']} samples in {m['build_seconds']} s")
    if args.report:
        sys.exit(report())


if __name__ == "__main__":
    main()
