"""The one split of VizWiz-Classification photos that the flaw scripts use, so the test photos never leak.

    python -m baselines.flaw_split            # once, after scripts/download_vizwiz_cls.py --all

    test     the photos in vizwiz_test.csv (the 2,397 we report accuracy on). Only for the one final measurement
             (baselines.flaw_check --split test --final); nothing is fitted, chosen or looked at on them.
    fit      80% of the rest: fitting flaw strengths and counting statistics (baselines.calibrate_flaws)
    val      20% of the rest: choosing between versions of the flaws and deciding when to stop
    dropped_near_duplicate   a non-test photo whose dHash is within 6 bits of a test photo (VizWiz users often take
             several shots of the same thing). The same rule the vizwiz_pool uses for the CycleGAN
             (generation.gan.index): near-blank photos, whose hash is noise, are never matched.
    dropped_unreadable       a non-test photo that can't be opened

fit / val is drawn once by photo name with a fixed seed. Writes <data root>/baselines/index/vizwiz_flaw_split.csv
(name, split, flags, hamming, nearest_test). Every flaw script reads it through split_rows / read_split.
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from camawaremoe.utils.paths import resolve_data_path

from .common import index_dir
from .index import VIZWIZ_FLAGS

SPLIT_CSV = "vizwiz_flaw_split.csv"
SPLITS = ("fit", "val", "test", "dropped_near_duplicate", "dropped_unreadable")
NEAR = 6          # dHash bits that may differ and still count as the same photo (configs/generate/*: exclude_hamming)
VAL_FRAC = 0.2
SEED = 0


def flags_of(v):
    """A ground-truth entry's quality flags as the index writes them: "BLR|FRM", "none" or "unknown"."""
    f = v.get("flaws")
    if f is None:
        return "unknown"
    return "|".join(k for k in VIZWIZ_FLAGS if k != "NON" and f.get(k)) or "none"


def assign_splits(names, test_names, bits, flat, ok, seed=SEED, val_frac=VAL_FRAC, near=NEAR):
    """split and (hamming, nearest test name) for each name. bits: (N, 64) bool dHash; flat: near-blank; ok: read.

    Test names are test. A non-test photo is dropped if unreadable, or if it isn't near-blank and is within `near`
    bits of a readable, non-blank test photo. The rest are shuffled by name with `seed`; val_frac of them are val."""
    from generation.sources import nearest
    names = list(names)
    test = np.array([n in test_names for n in names])
    ref = np.where(test & ok & ~flat)[0]
    cand = np.where(~test & ok)[0]
    hamming, nearest_test = np.full(len(names), -1), [""] * len(names)
    if len(ref) and len(cand):
        idx, dist = nearest(bits[cand], bits[ref])
        hamming[cand] = dist
        for c, i in zip(cand, idx, strict=True):
            nearest_test[c] = names[ref[i]]
    split = np.where(test, "test", "").astype(object)
    split[~test & ~ok] = "dropped_unreadable"
    split[cand[~flat[cand] & (hamming[cand] <= near)]] = "dropped_near_duplicate"
    rest = sorted(names[i] for i in np.where(split == "")[0])
    order = np.random.default_rng(seed).permutation(len(rest))
    val = {rest[i] for i in order[:int(round(val_frac * len(rest)))]}
    pos = {n: i for i, n in enumerate(names)}
    for n in rest:
        split[pos[n]] = "val" if n in val else "fit"
    return list(split), hamming, nearest_test


def check_split(df, test_names):
    """Refuse a split where a test photo, or a near-duplicate of one, is in fit or val."""
    used = df[df.split.isin(["fit", "val"])]
    leaked = set(used.name) & set(test_names)
    assert not leaked, f"{len(leaked)} test photos in fit/val, e.g. {sorted(leaked)[:3]}"
    assert set(df[df.split == "test"].name) == set(test_names), "the split's test photos aren't vizwiz_test.csv's"
    assert not set(used.name) & set(df[df.split == "dropped_near_duplicate"].name)
    close = used[(used.hamming >= 0) & (used.hamming <= NEAR) & ~used.flat]
    assert close.empty, f"{len(close)} fit/val photos are near-duplicates of test photos, e.g. {list(close.name[:3])}"


def read_split(index=None):
    """The split as a DataFrame (name, split, flags, hamming, nearest_test, flat); checked against vizwiz_test.csv."""
    from .data import read_index
    path = index_dir(index) / SPLIT_CSV
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m baselines.flaw_split first.")
    df = pd.read_csv(path, keep_default_na=False)
    check_split(df, set(read_index("vizwiz_test", index).name))
    return df


def split_rows(split, index=None):
    """[{path, name, flags}] of one split (fit / val / test), in name order, like data.vizwiz_rows' rows."""
    assert split in ("fit", "val", "test"), split
    df = read_split(index)
    root = resolve_data_path("vizwiz") / "images"
    return [{"path": root / r.name.split("_")[1] / r.name, "name": r.name, "flags": r.flags}
            for r in df[df.split == split].sort_values("name").itertuples()]


def _hash(path):
    from generation.sources import _hash_one
    return _hash_one(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    from generation.sources import hex_to_bits

    from .data import read_index
    root = resolve_data_path("vizwiz")
    gt = json.loads((root / "classification" / "ground_truth.json").read_text())
    names = sorted(gt)
    test_names = set(read_index("vizwiz_test", args.index).name)
    missing = test_names - set(names)
    assert not missing, f"{len(missing)} vizwiz_test.csv photos aren't in ground_truth.json"
    paths = [root / "images" / n.split("_")[1] / n for n in names]
    absent = [p for p in paths if not p.exists()]
    if absent:
        raise SystemExit(f"{len(absent)} of {len(paths)} VizWiz-Classification photos aren't on disk: run "
                         "scripts/download_vizwiz_cls.py --all first (every test photo is needed for the dHash check).")
    with Pool(args.workers) as pool:
        hashed = pool.map(_hash, paths, chunksize=32)
    ok = np.array([err is None for _, _, _, err in hashed])
    flat = np.array([bool(f) for _, _, f, err in hashed])
    bits = np.stack([hex_to_bits(h) if h else np.zeros(64, bool) for h, _, _, _ in hashed])
    split, hamming, nearest_test = assign_splits(names, test_names, bits, flat, ok)
    df = pd.DataFrame({"name": names, "split": split, "flags": [flags_of(gt[n]) for n in names],
                       "hamming": hamming, "nearest_test": nearest_test, "flat": flat})
    check_split(df, test_names)
    out = index_dir(args.index) / SPLIT_CSV
    df.to_csv(out, index=False)
    print(df.split.value_counts().to_string())
    known = df[df["flags"] != "unknown"]
    print("with quality flags:", known.split.value_counts().to_dict())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
