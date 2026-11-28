"""Camera settings: grid lookup, numeric encoding, and metadata dropout.

ImageNet-ES files carry no EXIF data. Each manual photo's folder name holds a setting index
(param_k), and the ImageNet-ES repo's settings/grid-options-*.csv maps k to ISO, shutter and
aperture. The grids are reproduced below; run `python meta.py --verify path/to/settings` once
to check them against the repo's CSVs.
"""
import math
import random

import numpy as np

# Order matches the repo CSVs: ISO varies fastest, then shutter, then aperture.
GRIDS = {
    "es-val": {  # 4 x 4 x 4 = 64 settings
        "iso": [200, 800, 3200, 12800],
        "shutter": [0.4, 1 / 20, 1 / 160, 1 / 1250],  # seconds
        "aperture": [5.0, 8.0, 13.0, 20.0],
    },
    "es-test": {  # 3 x 3 x 3 = 27 settings, all different from validation
        "iso": [250, 2000, 16000],
        "shutter": [1 / 4, 1 / 60, 1 / 1000],
        "aperture": [5.0, 9.0, 16.0],
    },
}

META_DIM = 5  # log ISO, log shutter, log aperture, exposure, light


def settings_for_param(split, k):
    """Map a 1-based param_k folder index to (iso, shutter_seconds, aperture)."""
    g = GRIDS[split]
    n_iso, n_ss = len(g["iso"]), len(g["shutter"])
    i = k - 1
    return (g["iso"][i % n_iso],
            g["shutter"][(i // n_iso) % n_ss],
            g["aperture"][i // (n_iso * n_ss)])


def _exposure(iso, t, n):
    # Relative sensor exposure: brighter with higher ISO and longer shutter, darker with larger f-number.
    return math.log2(iso * t / n ** 2)


def _range(values):
    return min(values), max(values)


# Normalization ranges come from the validation (training) grid, so test settings outside
# that range map slightly beyond [-1, 1]: the model sees genuinely unseen values.
_V = GRIDS["es-val"]
_R_ISO = _range([math.log2(v) for v in _V["iso"]])
_R_T = _range([math.log2(v) for v in _V["shutter"]])
_R_N = _range([math.log2(v) for v in _V["aperture"]])
_R_EXP = _range([_exposure(i, t, n) for i in _V["iso"] for t in _V["shutter"] for n in _V["aperture"]])


def _scale(x, r):
    lo, hi = r
    return 2 * (x - lo) / (hi - lo) - 1


def light_code(light):
    """ImageNet-ES light folders: l1 = lights on (+1), l5 = lights off (-1).
    Measured on the real data with gan.check_pairs: mean brightness l1 0.433 vs l5 0.341."""
    return 1.0 if str(light) == "l1" else -1.0


def encode(iso, shutter, aperture, light):
    """Numeric settings vector (META_DIM,) in roughly [-1, 1]."""
    return np.array([
        _scale(math.log2(iso), _R_ISO),
        _scale(math.log2(shutter), _R_T),
        _scale(math.log2(aperture), _R_N),
        _scale(_exposure(iso, shutter, aperture), _R_EXP),
        light_code(light),
    ], dtype=np.float32)


def with_dropout(meta, available, p_drop=0.25, training=True):
    """Classifier input: settings plus a 'missing' flag (META_DIM + 1,).

    Settings are hidden when unavailable (Tiny-ImageNet, auto-exposure, VizWiz) and, during
    training only, at random with probability p_drop. The coin is re-flipped every time the
    image is loaded, so the same photo is seen both with and without settings across epochs.
    """
    if (not available) or (training and random.random() < p_drop):
        return np.concatenate([np.zeros(META_DIM, np.float32), np.ones(1, np.float32)])
    return np.concatenate([np.asarray(meta, np.float32), np.zeros(1, np.float32)])


def _parse_shutter(s):
    s = str(s).strip()
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b)
    return float(s.replace('"', ".").rstrip("."))  # '0"4' means 0.4 s


def verify(settings_dir):
    """Check GRIDS against the ImageNet-ES repo's settings CSVs."""
    import pandas as pd
    from pathlib import Path
    files = {"es-val": "grid-options-4x4x4.csv", "es-test": "grid-options-3x3x3.csv"}
    for split, name in files.items():
        df = pd.read_csv(Path(settings_dir) / name)
        for _, r in df.iterrows():
            iso, t, n = settings_for_param(split, int(r["idx"]))
            assert iso == int(r["iso"]), (split, r["idx"])
            assert math.isclose(t, _parse_shutter(r["ss"]), rel_tol=1e-6), (split, r["idx"])
            assert math.isclose(n, float(str(r["aperture"]).lstrip("f"))), (split, r["idx"])
        print(f"{split}: all {len(df)} settings match")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", help="path to the ImageNet-ES repo's settings/ folder")
    args = ap.parse_args()
    if args.verify:
        verify(args.verify)
