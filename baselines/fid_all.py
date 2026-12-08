"""FID (and KID) of every extra training set against real photos: how far are the hand-coded, GAN and diffusion
images from real ones?

    python -m baselines.fid_all                                   # every default set that exists, all images
    python -m baselines.fid_all --n 200                           # a random 200 per set (fixed seed): a quick test
    python -m baselines.fid_all --sets v3=synthetic/systematic_v3_mixed/index_train.csv gan=<index_train.csv>

Each set is an index_train.csv (baselines.export, generation.*): paths relative to the data root. The default sets are
those below that exist, plus clean_tiny (the 90,000 clean Tiny ImageNet train photos) as the reference row:
    hand_v1 / hand_v2 / hand_v3     synthetic/systematic_mixed, systematic_v2_mixed, systematic_v3_mixed
    gan_es_p0, gan_es_p1            synthetic/gan_es_v2/gan_es_v2_pc150_p0, _p1
    cyclegan_vizwiz_p2              synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2
    diff_es_p0, diff_es_p1          synthetic/diff_es/diff_es_pc150_p0, _p1
    diff_vizwiz_p2                  synthetic/diff_vizwiz/diff_vizwiz_pc150_p2

Two real references, always all their photos (--n applies to the sets only):
    vizwiz   every VizWiz-Classification photo with split == "val" in baselines/index/vizwiz_flaw_split.csv: never
             a test photo, never a fit photo (hand-coded v2 / v3 were fitted on those)
    es       every ImageNet-ES tune-scene photo (manual and auto exposure) in the index: never es-test
Every image is centre-cropped to a square and shrunk to --res px (64 = the size our training images are made at),
then fed to pytorch-fid's Inception (2048-d pool features, as flaw_check and calibrate use). FID by
baselines.common.fid; KID (x 1000) as flaw_check.kid, from the same features.

Features are cached per set in <out>/features/<name>_<res>.npz (with --n: <name>_<res>_n<N>_s<seed>.npz) together
with the image paths, and reused while the paths are the same. Writes <out>/fid_all.md and fid_all.json.
Default out: <data root>/runs/baselines/fid_all. Needs the calibrate extra: uv sync --extra calibrate.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from camawaremoe.utils.paths import resolve_data_path

from .common import fid, runs_dir, set_seed, stored_path

DEFAULT_SETS = {
    "hand_v1": "synthetic/systematic_mixed",
    "hand_v2": "synthetic/systematic_v2_mixed",
    "hand_v3": "synthetic/systematic_v3_mixed",
    "gan_es_p0": "synthetic/gan_es_v2/gan_es_v2_pc150_p0",
    "gan_es_p1": "synthetic/gan_es_v2/gan_es_v2_pc150_p1",
    "cyclegan_vizwiz_p2": "synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2",
    "diff_es_p0": "synthetic/diff_es/diff_es_pc150_p0",
    "diff_es_p1": "synthetic/diff_es/diff_es_pc150_p1",
    "diff_vizwiz_p2": "synthetic/diff_vizwiz/diff_vizwiz_pc150_p2",
}
REFS = {"vizwiz": "VizWiz val", "es": "ES tune"}


class Leak(Exception):
    """A held-out photo (VizWiz test / fit, es-test) among a reference's photos."""


# --------------------------------------------------------------------------
# Image lists
# --------------------------------------------------------------------------
def sample(paths, n, seed):
    """All paths (n <= 0), else a random n of them (fixed seed), in their original order."""
    if n <= 0 or len(paths) <= n:
        return list(paths)
    pick = np.sort(np.random.default_rng([seed, 7]).choice(len(paths), n, replace=False))
    return [paths[i] for i in pick]


def set_paths(csv):
    df = pd.read_csv(resolve_data_path(csv), keep_default_na=False)
    return [resolve_data_path(p) for p in df.path]


def vizwiz_val_paths(index=None):
    """Every photo of the val split; refuses if any is a test or fit photo."""
    from .data import read_index
    from .flaw_split import read_split, split_rows
    rows = split_rows("val", index)
    names = {r["name"] for r in rows}
    split = read_split(index)
    banned = set(read_index("vizwiz_test", index).name) | set(split[split.split.isin(["fit", "test"])].name)
    leaked = names & banned
    if leaked:
        raise Leak(f"{len(leaked)} VizWiz test / fit photos in the val reference, e.g. {sorted(leaked)[:3]}")
    return [Path(r["path"]) for r in rows]


def es_tune_paths(index=None):
    """Every ES tune-scene photo, manual and auto exposure; refuses any es-test photo."""
    from .data import es_rows
    df = es_rows("tune", None, index)
    if "split" in df and (df.split == "es-test").any():
        raise Leak("es-test photos among the ES tune rows")
    return [Path(p) for p in df.path]


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
class Photos:
    """A torch Dataset of photos, centre-cropped and shrunk to res as flaw_check.load_photo, as [0, 1] CHW."""

    def __init__(self, paths, res):
        self.paths, self.res = paths, res

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch

        from .flaw_check import load_photo
        return torch.tensor(load_photo(self.paths[i], self.res)).permute(2, 0, 1).float() / 255.0


def inception(device):
    from pytorch_fid.inception import InceptionV3
    return InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()


def features(paths, args, model, device, log):
    """Inception pool features (N, 2048, float32 as the model gives them) of the photos, batched, decoded by
    DataLoader workers."""
    import torch
    from torch.utils.data import DataLoader
    loader = DataLoader(Photos(paths, args.res), batch_size=args.batch, num_workers=args.workers,
                        pin_memory=str(device).startswith("cuda"))
    out, done, t0 = [], 0, time.time()
    with torch.no_grad():
        for x in loader:
            out.append(model(x.to(device, non_blocking=True))[0].flatten(1).cpu().numpy())
            done += len(x)
            if len(out) % 50 == 0:
                log(f"    {done:,} / {len(paths):,} ({done / (time.time() - t0):.0f} img/s)")
    return np.concatenate(out) if out else np.zeros((0, 2048), np.float32)


def cached_features(name, paths, args, ctx, log):
    """features(), cached in <out>/features/ with the paths they came from; recomputed if the paths differ."""
    suffix = f"_n{args.n}_s{args.seed}" if args.n > 0 and not name.startswith("ref_") else ""
    cache = ctx["out"] / "features" / f"{name}_{args.res}{suffix}.npz"
    keys = np.array([stored_path(p) for p in paths])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["paths"], keys):
            log(f"  {name}: {len(keys):,} cached features ({cache.name})")
            return z["features"]
        log(f"  {name}: cache {cache.name} is for other images; recomputing")
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} images not found, e.g. {missing[0]}")
    if "model" not in ctx:
        ctx["model"] = inception(ctx["device"])
    f = features(paths, args, ctx["model"], ctx["device"], log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, features=f, paths=keys)
    return f


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def distances(a, refs, seed, kid_subsets):
    from .flaw_check import kid
    a, r = a.astype(np.float64), {}
    for ref, b in refs.items():
        b = None if b is None else b.astype(np.float64)
        ok = b is not None and len(a) >= 2 and len(b) >= 2
        r[f"fid_{ref}"] = fid(a, b) if ok else None
        r[f"kid_{ref}"] = 1000 * kid(a, b, np.random.default_rng([seed, 1]), n_subsets=kid_subsets)[0] if ok else None
    return r


def cell(v):
    return "n/a" if v is None else f"{v:.1f}" if abs(v) >= 0.1 else f"{v:.2f}"


def markdown(results, ref_n, args):
    def n_of(ref):
        return f"{ref_n[ref]:,}" if ref_n.get(ref) else "n/a"
    L = ["# FID of every extra training set vs real photos", "",
         f"Every image centre-cropped and shrunk to {args.res} px, pytorch-fid Inception pool features (2048-d). "
         + ("All images of each set." if args.n <= 0 else f"A random {args.n} images per set (seed {args.seed}).")
         + " KID x 1000.", "",
         f"| Set | n images | FID vs VizWiz val ({n_of('vizwiz')}) | KID vs VizWiz val | "
         f"FID vs ES tune ({n_of('es')}) | KID vs ES tune |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        if "error" in r:
            L.append(f"| {name} | n/a | {r['error']} | | | |")
        else:
            L.append(f"| {name} | {r['n']:,} | {cell(r['fid_vizwiz'])} | {cell(r['kid_vizwiz'])} | "
                     f"{cell(r['fid_es'])} | {cell(r['kid_es'])} |")
    L += ["", f"Lower = closer to real; FID is biased upward when a side has under ~2,000 images (VizWiz val has "
          f"{n_of('vizwiz')}), so compare sets with each other, not with published values."]
    return "\n".join(L) + "\n"


def default_sets():
    return [(name, f"{d}/index_train.csv") for name, d in DEFAULT_SETS.items()
            if resolve_data_path(f"{d}/index_train.csv").exists()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", help="name=<index_train.csv> (relative to the data root or absolute); "
                                             "default: every set listed above that exists")
    p.add_argument("--n", type=int, default=0, help="images per set: 0 = all (default), N = a random N (fixed seed)")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8, help="DataLoader workers decoding images")
    p.add_argument("--kid-subsets", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-clean-tiny", action="store_true", help="leave out the clean Tiny ImageNet row")
    p.add_argument("--device")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--out", help="folder (default <data root>/runs/baselines/fid_all)")
    args = p.parse_args(argv)
    if args.sets:
        sets = [s.split("=", 1) for s in args.sets]
        if any(len(s) != 2 for s in sets):
            raise SystemExit("--sets takes name=<index_train.csv>")
    else:
        sets = default_sets()
    set_seed(args.seed)
    from camawaremoe.utils.device import pick_device
    out = Path(args.out) if args.out else runs_dir() / "fid_all"
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"out": out, "device": pick_device(args.device)}
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    log(f"device {ctx['device']}, {args.res} px, sets: {', '.join(n for n, _ in sets) or 'none'}")
    refs = {}
    for ref, get in (("vizwiz", vizwiz_val_paths), ("es", es_tune_paths)):
        t = time.time()
        try:
            paths = get(args.index)
        except (FileNotFoundError, SystemExit) as e:      # no split file / no index: Leak is never caught
            log(f"reference {REFS[ref]}: not available ({e}); its columns are n/a")
            refs[ref] = None
            continue
        refs[ref] = cached_features(f"ref_{ref}", paths, args, ctx, log)
        log(f"reference {REFS[ref]}: {len(paths):,} photos in {time.time() - t:.0f}s")
    ref_n = {k: (len(v) if v is not None else None) for k, v in refs.items()}

    todo = [] if args.no_clean_tiny else [("clean_tiny", None)]
    results = {}
    for name, csv in todo + sets:
        t = time.time()
        try:
            if csv is None:
                from .data import tiny_from_index
                paths = [p for p, _ in tiny_from_index(args.index)[0]]
            else:
                paths = set_paths(csv)
            paths = sample(paths, args.n, args.seed)
            f = cached_features(name, paths, args, ctx, log)
        except (FileNotFoundError, OSError) as e:
            log(f"{name}: skipped ({e})")
            results[name] = {"path": csv or "tiny_imagenet train", "error": "missing images"}
            continue
        results[name] = {"path": csv or "tiny_imagenet train", "n": len(f), **distances(f, refs, args.seed,
                                                                                      args.kid_subsets)}
        r = results[name]
        log(f"{name}: {len(f):,} images, FID vizwiz {cell(r['fid_vizwiz'])} / es {cell(r['fid_es'])}, "
            f"KID vizwiz {cell(r['kid_vizwiz'])} / es {cell(r['kid_es'])} ({time.time() - t:.0f}s)")
    md = markdown(results, ref_n, args)
    (out / "fid_all.md").write_text(md)
    (out / "fid_all.json").write_text(json.dumps({"args": vars(args), "reference_n": ref_n, "results": results},
                                                 indent=2) + "\n")
    print(md)
    log(f"Wrote {out / 'fid_all.md'}")


if __name__ == "__main__":
    main()
