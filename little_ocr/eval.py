"""Evaluate trained arms on every row of the evaluation table.

Usage: python -m little_ocr.eval --arm A --arm B [--tag stage2]
The headline is the synthetic held-out number. The real rows are smoke tests.
"""
import argparse
import json

import numpy as np
import torch

from .classes import CLASSES, CLASSES_SHA256
from .config import DATA, ROOT
from .load import load_real, load_synthetic
from .model import Config, Recogniser, count_params, quantised_params
from .train import predict

NOERODE = DATA / "synthetic_noerode"
GAP_LIMIT = 0.02
EROSION_SHIFT_LIMIT = 0.02


def acc(pred, y, mask=None):
    if mask is not None:
        pred, y = pred[mask], y[mask]
    return float((pred == y).mean()) if len(y) else float("nan")


def per_class(pred, y, subset):
    out = {}
    for c in np.unique(y):
        m = y == c
        out[CLASSES[subset[c]]] = {"n": int(m.sum()), "top1": float((pred[m] == c).mean())}
    return out


def load_arm(arm, tag):
    state = torch.load(ROOT / "runs" / tag / f"arm{arm}.pt", weights_only=False)
    if state["classes_sha256"] != CLASSES_SHA256:
        raise SystemExit(f"arm {arm}: class list differs from the checkpoint")
    model = Recogniser(Config(**state["cfg"]))
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model, np.asarray(state["class_subset"]), state["log"]


def evaluate(arm, tag):
    model, subset, log = load_arm(arm, tag)
    xh, yh, invh, _, _ = load_synthetic("heldout", subset)
    xe, ye, inve, _, _ = load_synthetic("heldout", subset, root=NOERODE)
    if not (np.array_equal(yh, ye) and np.array_equal(invh, inve)):
        raise SystemExit("erosion-off set does not match the held-out set")
    xr, yr, _ = load_real(subset)
    xd, yd, _ = load_real(subset, dedup=True)
    ph, pe = predict(model, xh), predict(model, xe)
    pr, pd = predict(model, xr), predict(model, xd)
    total = count_params(model)
    quant = quantised_params(model) if model.cfg.ternary else 0
    return {
        "arm": arm,
        "epochs_trained": len(log["epochs"]),
        "finished": log.get("finished"),
        "params": total,
        "params_ternary": quant,
        "params_fp32": total - quant,
        "synthetic_heldout_all": acc(ph, yh),
        "synthetic_heldout_upright": acc(ph, yh, invh == 0),
        "synthetic_heldout_inverted": acc(ph, yh, invh == 1),
        "synthetic_heldout_erosion_off_all": acc(pe, ye),
        "synthetic_heldout_erosion_off_inverted": acc(pe, ye, inve == 1),
        "real_full": acc(pr, yr),
        "real_dedup": acc(pd, yd),
        "n": {"heldout": len(yh), "heldout_inverted": int((invh == 1).sum()),
              "real_full": len(yr), "real_dedup": len(yd),
              "real_classes": int(len(np.unique(yr)))},
        "real_per_class_dedup": per_class(pd, yd, subset),
    }


ROWS = [
    ("Synthetic held-out, all (headline)", "synthetic_heldout_all"),
    ("Synthetic held-out, upright", "synthetic_heldout_upright"),
    ("Synthetic held-out, inverted", "synthetic_heldout_inverted"),
    ("Synthetic held-out, erosion off, all", "synthetic_heldout_erosion_off_all"),
    ("Synthetic held-out, erosion off, inverted", "synthetic_heldout_erosion_off_inverted"),
    ("Real, full", "real_full"),
    ("Real, deduplicated", "real_dedup"),
]


def report(res):
    names = sorted(res)
    head = "".join(f"{'arm ' + a:>10}" for a in names)
    if len(names) == 2:
        head += f"{'A - B':>10}"
    print(f"{'set':<44}{head}")
    for label, key in ROWS:
        vals = [res[a][key] for a in names]
        line = "".join(f"{100 * v:9.2f}%" for v in vals)
        if len(names) == 2:
            line += f"{100 * (vals[0] - vals[1]):+9.2f}"
        print(f"{label:<44}{line}")
    for a in names:
        r = res[a]
        print(f"arm {a}: params {r['params']:,} (ternary {r['params_ternary']:,}, "
              f"fp32 {r['params_fp32']:,}), epochs {r['epochs_trained']}, "
              f"finished {r['finished']}")
    if len(names) == 2:
        a, b = res["A"], res["B"]
        gap = a["synthetic_heldout_all"] - b["synthetic_heldout_all"]
        gap_off = a["synthetic_heldout_erosion_off_all"] - b["synthetic_heldout_erosion_off_all"]
        print(f"stop condition (gap <= 2 points): {'PASS' if gap <= GAP_LIMIT else 'FAIL'} "
              f"(gap {100 * gap:+.2f})")
        shift = gap_off - gap
        print(f"erosion control: gap {100 * gap:+.2f}, gap erosion off {100 * gap_off:+.2f}, "
              f"shift {100 * shift:+.2f} points -> "
              f"{'ERODES THE COMPARISON' if abs(shift) > EROSION_SHIFT_LIMIT else 'within 2 points'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", choices=["A", "B"], required=True)
    ap.add_argument("--tag", default="stage2")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = {a: evaluate(a, args.tag) for a in sorted(set(args.arm))}
    report(res)
    out = ROOT / "runs" / args.tag / "eval.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
