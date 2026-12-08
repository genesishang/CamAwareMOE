"""How real does a training set look? The same checks for any extra set: hand-coded, GAN or diffusion.

    python -m baselines.set_check --sets v3=synthetic/systematic_v3_mixed/index_train.csv gan1=<index_train.csv>
    python -m baselines.set_check --sets gan1=... --ref es          # sets that imitate ImageNet-ES
    python -m baselines.set_check --split test --final --sets ...   # the one final measurement (logged)

Each set is an index_train.csv (baselines.export, generation.*): paths relative to the data root, optionally a `flaw`
column ("blur", "blur+framing", "camera", "clean"). --n of its images are drawn (fixed seed) and compared, at --res
px, with real photos:
    --ref vizwiz (default)  VizWiz photos of one split of baselines/index/vizwiz_flaw_split.csv (--split val by
                            default; test only with --final, logged to <data root>/runs/baselines/test_access.log
                            like flaw_check). The probe trains on fit photos.
    --ref es                ImageNet-ES tune-scene photos (the sets that imitate ImageNet-ES: GAN 1, the diffusion
                            U-Net, the camera part of ours). The scenes are split in two by scene id: one half for
                            the probe's training, the other for every measurement.
Per set (and, for --ref vizwiz, per flaw where the set has flaw labels: its images with that flaw vs the real
photos with that flag; for --ref es, its "camera" images too):
    KID on Inception features and on CLIP image features (ViT-B-32 openai), each next to clean Tiny ImageNet's
        distance to the same real photos; gap closed = the share of that distance the set removes
    FID on Inception features for the whole set (not per flaw) against all the real photos measured on, next to
        clean Tiny ImageNet's FID to them; only when both sides have at least --fid-min photos (default 500)
    precision / recall (Kynkaanniemi et al. 2019, Inception features)
    real-vs-fake probe: a small CNN trained to tell the set (half of its drawn images) from real photos (fit split /
        the probe half of the ES scenes), tested on the other half against the real photos measured on. AUC 0.5 =
        it can't tell them apart (better); 1.0 = always can
Writes <out>/<ref>_<split>_<res>/<set name>/set_check.md and .json, and one table across the sets:
<out>/set_check_<ref>_<split>_<res>.md.
Default out: <data root>/runs/baselines/set_check.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from camawaremoe.utils.paths import resolve_data_path

from .augment import FLAWS
from .common import fid, runs_dir, set_seed

FLAG_OF = {"dark": "DRK", "bright": "BRT", "blur": "BLR", "framing": "FRM", "rotation": "ROT", "obscured": "OBS"}
MIN_FLAW = 20      # per-flaw rows only when both sides have at least this many photos


def read_set(path, n, seed):
    """Up to n rows of an index_train.csv (fixed seed), paths made absolute."""
    df = pd.read_csv(resolve_data_path(path), keep_default_na=False)
    if len(df) > n:
        df = df.sample(n, random_state=seed)
    df = df.reset_index(drop=True)
    df["abs"] = [resolve_data_path(p) for p in df.path]
    missing = [p for p in df["abs"] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} of {len(df)} drawn images not found, e.g. {missing[0]}")
    return df


def flaw_rows(df, flaw):
    if "flaw" not in df:
        return np.array([], int)
    return np.array([i for i, v in enumerate(df["flaw"].astype(str)) if flaw in v.split("+")], int)


def real_vizwiz(split, n, seed, index):
    """(rows, flag sets) of up to n photos with quality flags from one split, fixed seed."""
    from .flaw_split import split_rows
    rows = [r for r in split_rows(split, index) if r["flags"] not in ("unknown", "")]
    if len(rows) > n:
        pick = np.sort(np.random.default_rng([seed, 5]).choice(len(rows), n, replace=False))
        rows = [rows[i] for i in pick]
    return rows, [set(str(r["flags"]).split("|")) for r in rows]


def real_es(n, seed, index):
    """(probe paths, measured paths): the ES tune scenes split in two by scene id, up to n photos each."""
    from .data import es_rows
    try:
        df = es_rows("tune", None, index)
    except (FileNotFoundError, SystemExit) as e:
        raise SystemExit(f"--ref es needs ImageNet-ES and its index (python -m baselines.index): {e}") from e
    scenes = sorted(df.scene_id.unique())
    np.random.default_rng([seed, 6]).shuffle(scenes)
    probe = set(scenes[:len(scenes) // 2])
    out = []
    for part in (df[df.scene_id.isin(probe)], df[~df.scene_id.isin(probe)]):
        part = part.sample(min(n, len(part)), random_state=seed)
        out.append([Path(p) for p in part.path])
    return out


def probe_auc(fake_train, real_train, fake_test, real_test, device, seed, epochs):
    """A small CNN telling set images (1) from real photos (0): AUC on the held-out pairs."""
    import torch

    from .flaw_check import auc, small_cnn, to_input
    torch.manual_seed(seed)
    x = to_input(np.concatenate([fake_train, real_train]))
    y = torch.tensor([1.0] * len(fake_train) + [0.0] * len(real_train))
    model = small_cnn(1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), 64):
            idx = order[i:i + 64]
            xb = x[idx]
            flip = torch.rand(len(xb), generator=gen) < 0.5
            xb[flip] = xb[flip].flip(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb.to(device))[:, 0], y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    test = np.concatenate([fake_test, real_test])
    with torch.no_grad():
        s = torch.cat([model(to_input(test[i:i + 256]).to(device))[:, 0].cpu() for i in range(0, len(test), 256)])
    return auc(s.numpy(), [True] * len(fake_test) + [False] * len(real_test))


def distances(feats_ours, feats_clean, feats_real, seed, subsets):
    from .flaw_check import gap_closed, kid
    ours = kid(feats_ours, feats_real, np.random.default_rng([seed, 1]), n_subsets=subsets)
    clean = kid(feats_clean, feats_real, np.random.default_rng([seed, 1]), n_subsets=subsets)
    return {"kid": ours[0], "kid_std": ours[1], "kid_tiny_clean": clean[0], "gap_closed": gap_closed(clean[0], ours[0])}


def fids(feats_ours, feats_clean, feats_real, fid_min):
    """FID of the set and of clean Tiny ImageNet to the real photos (Inception features); None when either side
    of a pair has fewer than fid_min photos."""
    from .flaw_check import gap_closed

    def one(a):
        return fid(a, feats_real) if min(len(a), len(feats_real)) >= fid_min else None
    ours, clean = one(feats_ours), one(feats_clean)
    return {"fid": ours, "fid_tiny_clean": clean,
            "gap_closed": gap_closed(clean, ours) if ours is not None and clean is not None else None,
            "fid_min": fid_min}


def check_set(name, path, args, real, clean, models, device, log):
    """All measures for one set. real: {"photos", "flags" (or None), "probe"}; clean: Tiny clean images."""
    from .flaw_check import inception_features, load_many, precision_recall
    df = read_set(path, args.n, args.seed)
    imgs = load_many(df["abs"].tolist(), args.res, args.workers)
    log(f"{name}: {len(df)} images from {path}")
    inc, models["inception"] = inception_features(imgs, device, models.get("inception"))
    cl = models["clip"].embed(imgs)
    feats = {"inception": inc, "clip": cl}
    out = {"path": str(path), "n": len(df), "has_flaw_labels": "flaw" in df}

    def measure(sel, real_idx):
        r = {}
        for kind in ("inception", "clip"):
            r[f"{kind}_kid"] = distances(feats[kind][sel], real["clean_" + kind], real[kind][real_idx], args.seed,
                                         args.kid_subsets)
        r["precision_recall"] = precision_recall(real["inception"][real_idx], inc[sel], args.k,
                                                 np.random.default_rng([args.seed, 2]))
        r["n_set"], r["n_real"] = int(len(sel)), int(len(real_idx))
        return r
    every = np.arange(len(df))
    out["all"] = measure(every, np.arange(len(real["photos"])))
    out["all"]["inception_fid"] = fids(inc, real["clean_inception"], real["inception"], args.fid_min)
    half = len(imgs) // 2
    out["probe_auc"] = probe_auc(imgs[half:], real["probe"], imgs[:half], real["photos"], device, args.seed,
                                 args.epochs)
    out["per_flaw"] = {}
    if real["flags"] is not None:
        for f in FLAWS:
            sel = flaw_rows(df, f)
            ridx = np.array([i for i, s in enumerate(real["flags"]) if FLAG_OF[f] in s], int)
            if len(sel) >= MIN_FLAW and len(ridx) >= MIN_FLAW:
                out["per_flaw"][f] = measure(sel, ridx)
    elif "flaw" in df:
        sel = np.array([i for i, v in enumerate(df["flaw"].astype(str)) if v == "camera"], int)
        if len(sel) >= MIN_FLAW:
            out["per_flaw"]["camera"] = measure(sel, np.arange(len(real["photos"])))
    log(f"{name} done")
    return out


def f3(v):
    return "n/a" if v is None else f"{v:.3f}"


def f1(v):
    return "n/a" if v is None else f"{v:.1f}"


def pct(v):
    return "n/a" if v is None else f"{100 * v:+.0f}%"


def row(label, r):
    i, c, p = r["inception_kid"], r["clip_kid"], r["precision_recall"]
    return (f"| {label} | {r['n_set']} | {r['n_real']} | {1000 * i['kid']:.1f} | {1000 * i['kid_tiny_clean']:.1f} | "
            f"{pct(i['gap_closed'])} | {1000 * c['kid']:.1f} | {1000 * c['kid_tiny_clean']:.1f} | "
            f"{pct(c['gap_closed'])} | {f3(p['precision'])} | {f3(p['recall'])} |")


HEAD = ["| Set | n set | n real | Inception KID | Tiny clean | Gap closed | CLIP KID | Tiny clean | Gap closed | "
        "Precision | Recall |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]


def describe(args):
    if args.ref == "es":
        return "ImageNet-ES tune-scene photos (the measured half of the scenes)"
    return {"val": "VizWiz photos of the val split (never fitted on)", "fit": "VizWiz photos of the fit split",
            "test": "VizWiz photos of the test split (vizwiz_test.csv): the one final measurement"}[args.split]


def set_markdown(name, r, args):
    L = [f"# set_check: {name}", "", f"{r['path']}: {r['n']} images drawn, compared at {args.res} px with "
         f"{describe(args)}. KID x 1000 (lower = closer); 'Tiny clean' = clean Tiny ImageNet photos' KID to the same "
         "real photos; gap closed = share of it the set removes.", "", *HEAD, row("all", r["all"])]
    L += [row(f, v) for f, v in r["per_flaw"].items()]
    F = r["all"]["inception_fid"]
    L += ["", f"FID (Inception, whole set vs all {r['all']['n_real']} real photos): {f1(F['fid'])}; Tiny clean "
          f"{f1(F['fid_tiny_clean'])}; gap closed {pct(F['gap_closed'])} (n/a when either side has fewer than "
          f"{F['fid_min']} photos)."]
    L += ["", f"Real-vs-fake probe AUC: {f3(r['probe_auc'])} (0.5 = can't tell the set from real photos; lower is "
          "better)."]
    return "\n".join(L) + "\n"


def combined_markdown(results, args):
    L = [f"# set_check across sets: {describe(args)}", "", f"--n {args.n}, {args.res} px, seed {args.seed}. KID x 1000 "
         "(lower = closer); FID on Inception features, whole set vs all the real photos (n/a when either side has "
         f"fewer than {args.fid_min}); gap closed = share of clean Tiny ImageNet's distance the set removes; probe "
         "AUC 0.5 = can't tell the set from real photos.", "",
         "| Set | n | Inception KID | Gap closed | FID | Tiny clean FID | Gap closed | CLIP KID | Gap closed | "
         "Precision | Recall | Probe AUC |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        a = r["all"]
        L.append(f"| {name} | {r['n']} | {1000 * a['inception_kid']['kid']:.1f} | "
                 f"{pct(a['inception_kid']['gap_closed'])} | {f1(a['inception_fid']['fid'])} | "
                 f"{f1(a['inception_fid']['fid_tiny_clean'])} | {pct(a['inception_fid']['gap_closed'])} | "
                 f"{1000 * a['clip_kid']['kid']:.1f} | "
                 f"{pct(a['clip_kid']['gap_closed'])} | "
                 f"{f3(a['precision_recall']['precision'])} | {f3(a['precision_recall']['recall'])} | "
                 f"{f3(r['probe_auc'])} |")
    flaws = [f for f in FLAWS + ["camera"] if any(f in r["per_flaw"] for r in results.values())]
    if flaws:
        L += ["", "## Per flaw: CLIP KID x 1000 (gap closed)", "",
              "| Flaw | " + " | ".join(results) + " |", "|---|" + "---:|" * len(results)]
        for f in flaws:
            cells = [f"{1000 * r['per_flaw'][f]['clip_kid']['kid']:.1f} "
                     f"({pct(r['per_flaw'][f]['clip_kid']['gap_closed'])})"
                     if f in r["per_flaw"] else "n/a" for r in results.values()]
            L.append(f"| {f} | " + " | ".join(cells) + " |")
        L += ["", "## Per flaw: Inception KID x 1000 (gap closed)", "",
              "| Flaw | " + " | ".join(results) + " |", "|---|" + "---:|" * len(results)]
        for f in flaws:
            cells = [f"{1000 * r['per_flaw'][f]['inception_kid']['kid']:.1f} "
                     f"({pct(r['per_flaw'][f]['inception_kid']['gap_closed'])})"
                     if f in r["per_flaw"] else "n/a" for r in results.values()]
            L.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True, help="name=<index_train.csv> (relative to the data root or "
                                                            "absolute)")
    p.add_argument("--ref", choices=("vizwiz", "es"), default="vizwiz")
    p.add_argument("--split", choices=("fit", "val", "test"), default="val", help="VizWiz photos; test needs --final")
    p.add_argument("--final", action="store_true", help="allow --split test: the one final measurement (logged)")
    p.add_argument("--n", type=int, default=1000, help="images per set (and real photos at most)")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--kid-subsets", type=int, default=50)
    p.add_argument("--fid-min", type=int, default=500, help="FID only when both sides have at least this many photos")
    p.add_argument("--epochs", type=int, default=8, help="real-vs-fake probe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device")
    p.add_argument("--index")
    p.add_argument("--out", help="folder (default <data root>/runs/baselines/set_check)")
    args = p.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("--split test is the one final measurement on the photos we report accuracy on: add --final "
                         "only once every choice is frozen. Use --split val.")
    if args.ref == "es" and args.split != "val":
        raise SystemExit("--ref es always uses the ES tune scenes; --split / --final are for --ref vizwiz")
    sets = [s.split("=", 1) for s in args.sets]
    if any(len(s) != 2 for s in sets):
        raise SystemExit("--sets takes name=<index_train.csv>")
    from .flaw_check import Clip, inception_features, load_many, log_test_access
    if args.split == "test":
        import sys
        log_test_access(sys.argv[1:] if argv is None else list(argv), script="baselines.set_check")
    out = Path(args.out) if args.out else runs_dir() / "set_check"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    from camawaremoe.utils.device import pick_device

    from .data import tiny_from_index
    device = pick_device(args.device)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    if args.ref == "vizwiz":
        rows, flags = real_vizwiz(args.split, args.n, args.seed, args.index)
        probe_rows, _ = real_vizwiz("fit", args.n // 2, args.seed, args.index)
        photos, probe = [r["path"] for r in rows], [r["path"] for r in probe_rows]
    else:
        probe, photos = real_es(args.n, args.seed, args.index)
        flags = None
    real = {"photos": load_many(photos, args.res, args.workers), "probe": load_many(probe, args.res, args.workers),
            "flags": flags}
    train, _ = tiny_from_index(args.index)
    pick = np.random.default_rng([args.seed, 4]).choice(len(train), min(args.n, len(train)), replace=False)
    clean = load_many([train[i][0] for i in pick], args.res, args.workers)
    log(f"real: {len(real['photos'])} photos ({describe(args)}), probe {len(real['probe'])}; Tiny clean {len(clean)}")
    models = {"clip": Clip(device)}
    real["inception"], models["inception"] = inception_features(real["photos"], device)
    real["clean_inception"], _ = inception_features(clean, device, models["inception"])
    real["clip"], real["clean_clip"] = models["clip"].embed(real["photos"]), models["clip"].embed(clean)

    results = {}
    for name, path in sets:
        r = check_set(name, path, args, real, clean, models, device, log)
        r.update(ref=args.ref, split=args.split, res=args.res)
        results[name] = r
        folder = out / f"{args.ref}_{args.split}_{args.res}" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "set_check.json").write_text(json.dumps(r, indent=2) + "\n")
        (folder / "set_check.md").write_text(set_markdown(name, r, args))
    md = combined_markdown(results, args)
    (out / f"set_check_{args.ref}_{args.split}_{args.res}.md").write_text(md)
    (out / f"set_check_{args.ref}_{args.split}_{args.res}.json").write_text(json.dumps(
        {"args": vars(args), "results": results}, indent=2) + "\n")
    print(md)
    log(f"Wrote {out}")


if __name__ == "__main__":
    main()
