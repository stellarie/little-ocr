"""Load the W001 shards into memory and map labels onto a class subset."""
import numpy as np

from .classes import CLASSES
from .config import REAL_DIR, SYNTH_DIR

N_CLASSES = len(CLASSES)
SUBSET_SEED = 0


def pick_classes(n):
    """Global class indices for an n-class run. All classes when n covers them.

    A subset takes 60 percent of its classes from the real set, so the real
    evaluation path runs in a small run. The rest come from the other classes.
    """
    if n >= N_CLASSES:
        return np.arange(N_CLASSES)
    rng = np.random.RandomState(SUBSET_SEED)
    real = np.unique(np.load(REAL_DIR / "real.y.npy"))
    other = np.setdiff1d(np.arange(N_CLASSES), real)
    n_real = min(len(real), round(0.6 * n))
    pick = np.concatenate([rng.choice(real, n_real, replace=False),
                           rng.choice(other, n - n_real, replace=False)])
    return np.sort(pick)


def class_lut(subset):
    lut = np.full(N_CLASSES, -1, dtype=np.int64)
    lut[subset] = np.arange(len(subset))
    return lut


def load_synthetic(split, subset=None, root=SYNTH_DIR):
    """Return x (n,32,32) uint8, local labels, inverted flags, font index, font names."""
    xs, ys, invs, fonts = [], [], [], []
    names = sorted(p.name[: -len(".x.npy")] for p in (root / split).glob("*.x.npy"))
    for fi, name in enumerate(names):
        base = root / split / name
        xs.append(np.load(f"{base}.x.npy"))
        ys.append(np.load(f"{base}.y.npy"))
        invs.append(np.load(f"{base}.inv.npy"))
        fonts.append(np.full(len(ys[-1]), fi, dtype=np.int16))
    x, y = np.concatenate(xs), np.concatenate(ys).astype(np.int64)
    inv, font = np.concatenate(invs), np.concatenate(fonts)
    if subset is not None:
        y = class_lut(subset)[y]
        keep = y >= 0
        x, y, inv, font = x[keep], y[keep], inv[keep], font[keep]
    return x, y, inv, font, names


def load_real(subset=None, dedup=False):
    x = np.load(REAL_DIR / "real.x.npy")
    y = np.load(REAL_DIR / "real.y.npy").astype(np.int64)
    inv = np.load(REAL_DIR / "real.inv.npy")
    if dedup:
        idx = np.load(REAL_DIR / "real.dedup_index.npy")
        x, y, inv = x[idx], y[idx], inv[idx]
    if subset is not None:
        y = class_lut(subset)[y]
        keep = y >= 0
        x, y, inv = x[keep], y[keep], inv[keep]
    return x, y, inv
