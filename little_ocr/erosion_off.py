"""Render the held-out fonts again with ink erosion off.

Only ``ERODE_SCALE`` changes. Geometry and appearance draws stay the same,
because ``draw_look`` still consumes one draw for the scale. Therefore labels,
polarity flags, and upright cells match the W001 held-out shards exactly.
The output goes beside the W001 data and never replaces it.
"""
import numpy as np

from . import fonts, render
from .config import DATA, SYNTH_DIR
from .data import _shard_name

OUT = DATA / "synthetic_noerode" / "heldout"


def main():
    render.ERODE_SCALE = (0.0, 0.0)
    recs, _ = fonts.enumerate_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    total = same_upright = same_inv = n_inv = 0
    for rec in (r for r in recs if r["split"] == "heldout"):
        font_id, x, y, inv = render.render_font(rec)
        name = _shard_name(font_id)
        ref = SYNTH_DIR / "heldout" / name
        rx, ry, rinv = (np.load(f"{ref}.{k}.npy") for k in ("x", "y", "inv"))
        if not (np.array_equal(y, ry) and np.array_equal(inv, rinv)):
            raise SystemExit(f"{name}: labels or polarity differ from W001")
        np.save(OUT / f"{name}.x.npy", x)
        np.save(OUT / f"{name}.y.npy", y)
        np.save(OUT / f"{name}.inv.npy", inv)
        eq = (x == rx).reshape(len(x), -1).all(axis=1)
        total += len(y)
        n_inv += int(inv.sum())
        same_upright += int(eq[inv == 0].sum())
        same_inv += int(eq[inv == 1].sum())
        print(f"{name}: {len(y)} cells, inverted {int(inv.sum())}", flush=True)
    print(f"total {total}; upright cells byte-identical to W001: {same_upright} "
          f"of {total - n_inv}; inverted cells identical: {same_inv} of {n_inv}")


if __name__ == "__main__":
    main()
