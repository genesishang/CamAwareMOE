"""How realistic, and how useful, is every extra training set? One run, one folder for the report.

    python -m baselines.realism_report                         # every default set that exists, all images
    python -m baselines.realism_report --n 200                 # a random 200 per set (fixed seed): a quick test
    python -m baselines.realism_report --sets v3=synthetic/systematic_v3_mixed/index_train.csv gan=<index_train.csv>

The sets (default: those that exist; --sets name=<index_train.csv> to choose), as baselines.fid_all has them:
    clean_tiny                          the 90,000 clean Tiny ImageNet train photos: the reference row
    hand_v1 / hand_v2 / hand_v3         synthetic/systematic_mixed, systematic_v2_mixed, systematic_v3_mixed
    gan_es_p0, gan_es_p1                synthetic/gan_es_v2/gan_es_v2_pc150_p0, _p1
    cyclegan_vizwiz_p2                  synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2
    diff_es_p0, diff_es_p1              synthetic/diff_es/diff_es_pc150_p0, _p1
    diff_vizwiz_p2                      synthetic/diff_vizwiz/diff_vizwiz_pc150_p2
camera-style = gan_es_*, diff_es_* (imitate ImageNet-ES); BLV-style = hand_*, cyclegan_vizwiz_p2, diff_vizwiz_p2.

Two real references, never a test photo (and nothing is fitted on them):
    vizwiz   every VizWiz-Classification photo with split == "val" in baselines/index/vizwiz_flaw_split.csv
             (fid_all.vizwiz_val_paths refuses any test / fit photo)
    es       the measured half of the ImageNet-ES tune scenes, split in two by scene id (set_check.real_es). Never
             es-test (fid_all.es_tune_paths refuses it)

Per set and reference (every image centre-cropped and shrunk to --res px, as fid_all and set_check):
    FID, KID x 1000 (Inception pool features) and CLIP-KID x 1000 (CLIP ViT-B-32 openai image features), on all of
        the set's images (--n to subsample) against all the measured real photos; gap closed = the share of
        clean_tiny's distance to the same photos that the set removes
    precision / recall (k=--k, Inception), on a fixed sample of --n-pr images (and at most --n-pr real photos)
    discriminator AUC on the same sample, with two trained GAN discriminators as fixed judges (never trained here):
        D_B    the CycleGAN's "real VizWiz photo?" discriminator (--cyclegan-config's model/last.pt), every set
        GAN 1  the camera GAN's PatchDiscriminator (--gan-es-config's model/last.pt), which also needs each image's
               clean original and camera settings: camera-style sets against the ES photos only
        AUC of the discriminator's mean output, real photos = 1, the set's images = 0; 0.5 = can't tell them apart.
        A missing checkpoint skips that metric (n/a, with the reason)
    extras: median brightness and log10 sharpness of set and real photos, and their Wasserstein distances
    object kept: top-1 accuracy of the pretrained ResNet-50 (ImageNet weights, 1,000 scores cut to the 200 Tiny
        classes as row 1a, baselines.test.PretrainedTo200) on the sample, with the set's own labels
    realism vs usefulness: the ResNet-50 row trained with the set, from baseline_results.csv (--results)
    hand-coded sets: the same per flaw (clean, camera, the six flaws, "two flaws"), against VizWiz val photos with
        that quality flag ("camera" against the measured ES photos, "two flaws" against photos with two or more)

Writes <data root>/runs/baselines/realism_report/ (--out): README.md, report.md, metrics.csv, metrics.json,
figures/*.png, per_set/<name>/, features/ (cached features: reruns only measure). Needs the calibrate extra
(pytorch-fid's Inception): uv sync --extra calibrate.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from camawaremoe.utils.paths import resolve_data_path

from .augment import FLAWS
from .common import REPO_ROOT, frechet_distance, runs_dir, set_seed, stored_path
from .fid_all import DEFAULT_SETS, Leak, es_tune_paths, sample, vizwiz_val_paths

REFS = {"vizwiz": "VizWiz val", "es": "ES tune (measured half)"}
STYLES = ("reference", "camera-style", "BLV-style", "other")
# The experiment-table rows trained with each set (configs/baselines/experiments.yaml), ResNet-50 (the a runs).
TRAIN_ROWS = [("14a", "no extra data", []),
              ("19a", "90k clean copies", ["clean_tiny"]),
              ("15a", "GAN parts p0 + p1 + p2 together", ["gan_es_p0", "gan_es_p1", "cyclegan_vizwiz_p2"]),
              ("16a", "diffusion parts p0 + p1 + p2 together", ["diff_es_p0", "diff_es_p1", "diff_vizwiz_p2"]),
              ("20a", "hand-coded v1", ["hand_v1"]),
              ("21a", "hand-coded v2", ["hand_v2"]),
              ("22a", "hand-coded v3", ["hand_v3"])]
FLAW_GROUPS = ["clean", "camera", *FLAWS, "two flaws"]
FLAG_OF = {"dark": "DRK", "bright": "BRT", "blur": "BLR", "framing": "FRM", "rotation": "ROT", "obscured": "OBS"}
# Validated categorical palette (flaw_check.COLORS), one fixed colour per meaning.
REF_COLOR = {"vizwiz": "#f47230", "es": "#257de0"}
STYLE_COLOR = {"reference": "#00b894", "camera-style": "#257de0", "BLV-style": "#f47230", "other": "#f2a600"}
# The two GAN discriminators used as fixed judges: key -> (label, checkpoint entry).
DISCS = {"d_b": ("D_B (CycleGAN)", "D_B"), "d_gan1": ("GAN 1 D", "D")}
DISC_COLOR = {"d_b": "#f47230", "d_gan1": "#257de0"}
NO_CAMERA = "n/a (no clean source/settings)"
CAMERA_COLS = ("capture", "light", "iso", "shutter", "aperture")


def style_of(name):
    if name == "clean_tiny":
        return "reference"
    if name.startswith(("gan_es", "diff_es")):
        return "camera-style"
    if name.startswith(("hand_", "cyclegan_vizwiz", "diff_vizwiz")):
        return "BLV-style"
    return "other"


def train_row_of(name):
    for row, label, sets in TRAIN_ROWS:
        if name in sets:
            return row, (label if len(sets) > 1 else "")
    return None, ""


# --------------------------------------------------------------------------
# Models (module-level, so tests can put small ones in their place)
# --------------------------------------------------------------------------
def inception(device):
    from . import fid_all
    return fid_all.inception(device)


def clip_model(device):
    """flaw_check.Clip: .preprocess (PIL -> tensor) and .model.encode_image."""
    from .flaw_check import Clip
    return Clip(device)


def object_model(device):
    """Row 1a: ImageNet-1K ResNet-50, scores of the 200 Tiny classes."""
    from .test import PretrainedTo200
    return PretrainedTo200(True, "resnet50").to(device).eval()


# --------------------------------------------------------------------------
# Features: Inception, CLIP, brightness and sharpness in one pass over the images
# --------------------------------------------------------------------------
class Frames:
    """Photos as flaw_check.load_photo gives them (uint8, res x res) and CLIP's preprocessing of the same."""

    def __init__(self, paths, res, clip_pre):
        self.paths, self.res, self.clip_pre = paths, res, clip_pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from PIL import Image

        from .flaw_check import load_photo
        a = load_photo(self.paths[i], self.res)
        return torch.from_numpy(a.copy()), self.clip_pre(Image.fromarray(a))


def extract(paths, args, ctx, log):
    import torch
    from torch.utils.data import DataLoader

    from .calibrate import to_tensor
    from .flaw_check import simple_stats
    if "inception" not in ctx:
        ctx["inception"] = inception(ctx["device"])
    if "clip" not in ctx:
        ctx["clip"] = clip_model(ctx["device"])
    dev, clip = ctx["device"], ctx["clip"]
    loader = DataLoader(Frames(paths, args.res, clip.preprocess), batch_size=args.batch, num_workers=args.workers,
                        pin_memory=str(dev).startswith("cuda"))
    out = {k: [] for k in ("inception", "clip", "brightness", "log_sharpness")}
    done, t0 = 0, time.time()
    with torch.no_grad():
        for u8, c in loader:
            arr = u8.numpy()
            out["inception"].append(ctx["inception"](to_tensor(arr).to(dev))[0].flatten(1).float().cpu().numpy())
            out["clip"].append(clip.model.encode_image(c.to(dev)).float().cpu().numpy())
            s = simple_stats(arr)
            out["brightness"].append(s["brightness"])
            out["log_sharpness"].append(s["log_sharpness"])
            done += len(arr)
            if len(out["clip"]) % 50 == 0:
                log(f"    {done:,} / {len(paths):,} ({done / (time.time() - t0):.0f} img/s)")
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def cached(name, paths, args, ctx, log):
    """extract(), cached in <out>/features/<name>_<res>.npz with the paths it came from; recomputed if they differ."""
    cache = ctx["out"] / "features" / f"{name}_{args.res}.npz"
    keys = np.array([stored_path(p) for p in paths])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["paths"], keys):
            log(f"  {name}: {len(keys):,} cached features")
            return {k: z[k] for k in z.files if k != "paths"}
        log(f"  {name}: cache is for other images; recomputing")
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} images not found, e.g. {missing[0]}")
    f = extract(paths, args, ctx, log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=keys, **f)
    return f


# --------------------------------------------------------------------------
# The sets and the real photos
# --------------------------------------------------------------------------
def set_table(csv, args):
    """The set's rows (path absolute, label 0-199, flaw or '', and the camera columns capture / light / iso / shutter
    / aperture when the CSV has them), all or a random --n (fid_all.sample)."""
    from .data import CLASS_INDEX, tiny_from_index
    if csv is None:
        items = tiny_from_index(args.index)[0]
        df = pd.DataFrame({"path": [str(p) for p, _ in items], "label": [lab for _, lab in items]})
    else:
        df = pd.read_csv(resolve_data_path(csv), keep_default_na=False)
        if "role" in df:
            df = df[df.role.isin(["train", ""])]
        if "label" not in df:
            df["label"] = df.wnid.map(CLASS_INDEX)
        df["path"] = [str(resolve_data_path(p)) for p in df.path]
    if "flaw" not in df:
        df["flaw"] = ""
    df = df[["path", "label", "flaw", *[c for c in CAMERA_COLS if c in df]]].reset_index(drop=True)
    return df.iloc[sample(list(range(len(df))), args.n, args.seed)].reset_index(drop=True)


def pick(n_total, k, seed, tag):
    """A fixed random k of range(n_total) (all if fewer), in random order."""
    rng = np.random.default_rng([seed, tag])
    return rng.permutation(n_total)[:k] if k > 0 else rng.permutation(n_total)


def missing_files(paths):
    missing = [p for p in paths if not Path(p).exists()]
    return f"{len(missing):,} of {len(paths):,} photos not found, e.g. {missing[0]}" if missing else ""


def es_camera(row):
    """An ES index row (or a camera set's index_train.csv row) as a generation.gan.settings camera dict, or None
    when its settings are unknown (a manual photo without ISO / shutter / aperture, or no capture type)."""
    capture, light = str(row.get("capture", "")), str(row.get("light", ""))
    if light not in ("l1", "l5"):
        return None
    if capture == "auto":
        return {"mode": "auto_exposure", "light": light, "iso": None, "shutter_s": None, "aperture": None}
    if capture == "manual":
        try:
            iso, shutter, aperture = float(row["iso"]), float(row["shutter"]), float(row["aperture"])
        except (KeyError, TypeError, ValueError):
            return None
        if not all(np.isfinite([iso, shutter, aperture])):
            return None
        return {"mode": "param_control", "light": light, "iso": iso, "shutter_s": shutter, "aperture": aperture}
    return None


def reference_paths(args):
    """{ref: {paths, flags (vizwiz), cameras (es: {path: (clean original, camera)})} or the reason it is not
    available}: only lists and file checks, no features. Leak (a test / fit / es-test photo among them) is never
    caught."""
    from .data import es_rows
    from .flaw_split import split_rows
    from .set_check import real_es
    refs = {}
    try:
        paths = vizwiz_val_paths(args.index)
        rows = split_rows("val", args.index)
        assert [Path(r["path"]) for r in rows] == paths
        refs["vizwiz"] = {"paths": paths, "flags": [str(r["flags"]) for r in rows], "cameras": None}
    except (FileNotFoundError, SystemExit) as e:
        refs["vizwiz"] = str(e) or "no VizWiz split"
    try:
        tune = {stored_path(p) for p in es_tune_paths(args.index)}
        _, measured = real_es(10 ** 9, args.seed, args.index)       # the other half is not used here
        if not {stored_path(p) for p in measured} <= tune:
            raise Leak("ES reference photos that are not ES tune photos")
        cameras = {}
        for r in es_rows("tune", None, args.index).to_dict("records"):
            ref_path = r.get("ref_path")
            if isinstance(ref_path, str) and ref_path:
                cameras[stored_path(r["path"])] = (ref_path, es_camera(r))
        refs["es"] = {"paths": sorted(measured), "flags": None, "cameras": cameras}
    except (FileNotFoundError, SystemExit) as e:
        refs["es"] = str(e) or "no ImageNet-ES index"
    for ref, r in refs.items():
        if isinstance(r, dict):
            refs[ref] = (missing_files(r["paths"]) or r) if r["paths"] else "no measured photos"
    return refs


def reference_features(refs, args, ctx, log):
    """Features and the fixed P/R sample (also the discriminators' sample) for each available reference (None for
    the skipped ones)."""
    from .flaw_check import load_many
    for ref, r in refs.items():
        if r is None:
            continue
        r["feats"] = cached(f"ref_{ref}", r["paths"], args, ctx, log)
        r["pr_idx"] = pick(len(r["paths"]), args.n_pr, args.seed, 31)
        r["pr_paths"] = [r["paths"][i] for i in r["pr_idx"]]
        r["pr_imgs"] = load_many(r["pr_paths"], args.res, max(1, args.workers))
        log(f"reference {REFS[ref]}: {len(r['paths']):,} measured photos, {len(r['pr_idx']):,} in the fixed sample")
    return refs


def real_groups(ref):
    """Per flaw group, indices of the VizWiz val photos with that flag (photos without flags left out)."""
    flags = [set(f.split("|")) if f not in ("unknown", "") else None for f in ref["flags"]]
    six = set(FLAG_OF.values())

    def where(cond):
        return np.array([i for i, s in enumerate(flags) if s is not None and cond(s)], int)
    out = {"clean": where(lambda s: s == {"none"}), "two flaws": where(lambda s: len(s & six) >= 2)}
    out.update({f: where(lambda s, g=FLAG_OF[f]: g in s) for f in FLAWS})
    return out


def set_groups(flaws):
    flaws = [str(f) for f in flaws]
    out = {g: np.array([i for i, f in enumerate(flaws) if f == g], int) for g in ["clean", "camera", *FLAWS]}
    out["two flaws"] = np.array([i for i, f in enumerate(flaws) if "+" in f], int)
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def gaussian(f):
    f = f.astype(np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def distances(a, b, args, ga=None, gb=None):
    """FID, KID and CLIP-KID (x 1000, mean and std) of feature dicts a vs b."""
    from .flaw_check import kid
    ok = len(a["inception"]) >= 2 and len(b["inception"]) >= 2
    if not ok:
        return {k: None for k in ("fid", "kid", "kid_std", "clip_kid", "clip_kid_std")}
    ga, gb = ga or gaussian(a["inception"]), gb or gaussian(b["inception"])
    k = kid(a["inception"].astype(np.float64), b["inception"].astype(np.float64),
            np.random.default_rng([args.seed, 1]), n_subsets=args.kid_subsets)
    c = kid(a["clip"].astype(np.float64), b["clip"].astype(np.float64), np.random.default_rng([args.seed, 1]),
            n_subsets=args.kid_subsets)
    return {"fid": frechet_distance(*ga, *gb), "kid": 1000 * k[0], "kid_std": 1000 * k[1],
            "clip_kid": 1000 * c[0], "clip_kid_std": 1000 * c[1]}


def gaps(r, clean):
    from .flaw_check import gap_closed
    for m in ("fid", "kid", "clip_kid"):
        ok = r.get(m) is not None and clean is not None and clean.get(m) is not None
        r[f"{m}_gap"] = gap_closed(clean[m], r[m]) if ok else None
    return r


def extras(a, b):
    from scipy.stats import wasserstein_distance
    out = {}
    for s in ("brightness", "log_sharpness"):
        out[f"{s}_median"] = float(np.median(a[s])) if len(a[s]) else None
        out[f"{s}_median_real"] = float(np.median(b[s])) if len(b[s]) else None
        out[f"w_{s}"] = float(wasserstein_distance(a[s], b[s])) if len(a[s]) and len(b[s]) else None
    return out


def pr(a_inc, b_inc, args):
    from .flaw_check import precision_recall
    if min(len(a_inc), len(b_inc)) <= args.k:
        return {"precision": None, "recall": None, "n_pr": 0}
    r = precision_recall(b_inc.astype(np.float64), a_inc.astype(np.float64), args.k,
                         np.random.default_rng([args.seed, 2]))
    return {"precision": r["precision"], "recall": r["recall"], "n_pr": r["n"]}


# --------------------------------------------------------------------------
# Discriminator AUC: the trained GAN discriminators as fixed "is it real?" judges
# --------------------------------------------------------------------------
def load_discriminator(key, config, device):
    """{"model", "res", "path"} for DISCS[key] from the GAN config's model/last.pt (generation.gan.common.checkpoint),
    or a string saying why the metric is skipped. d_b: the CycleGAN's D_B (ImageDiscriminator); d_gan1: GAN 1's D
    (PatchDiscriminator, conditioned on the clean original and the camera). Never raises."""
    import torch

    from generation.gan.common import checkpoint, load_gan_config
    from generation.gan.models import ImageDiscriminator, PatchDiscriminator
    from generation.gan.settings import COND_DIM
    want = "cyclegan" if key == "d_b" else "gan_es"
    try:
        cfg = load_gan_config(config)
    except (SystemExit, OSError) as e:
        return f"n/a (config {config}: {e})"
    if cfg.get("mode") != want:
        return f"n/a ({config} is mode {cfg.get('mode')!r}, not {want})"
    path = checkpoint(cfg)
    if not path.exists():
        return f"n/a (no checkpoint at {path})"
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = ImageDiscriminator() if key == "d_b" else PatchDiscriminator(meta_dim=ck.get("cond_dim", COND_DIM))
        model.load_state_dict(ck[DISCS[key][1]])
        res = int(ck["train"]["res"])
    except Exception as e:  # noqa: BLE001 (a bad checkpoint skips this metric, never the run)
        return f"n/a (could not load {DISCS[key][1]} from {path}: {type(e).__name__}: {e})"
    return {"model": model.to(device).eval(), "res": res, "path": str(path)}


class DiscInputs:
    """What a discriminator saw in training (generation.gan.train / data), at its training res, as [-1, 1] tensors:
    the image resized on its short side and centre-cropped (data.load_rgb: ImageSet's resize-and-crop without the
    random crop; PairedCaptures' real photo), and for GAN 1 also the clean original as the generator gets it
    (data.load_clean: centre-cropped, 64 px, upscaled) and the camera condition (settings.condition)."""

    def __init__(self, items, res):
        self.items, self.res = items, res          # items: path, or (path, clean path, camera)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch

        from generation.gan.data import load_clean, load_rgb
        from generation.gan.settings import condition
        it = self.items[i]
        if isinstance(it, tuple):
            path, clean, cam = it
            return load_rgb(path, self.res), load_clean(clean, self.res), torch.from_numpy(condition(cam))
        return load_rgb(it, self.res)


def disc_scores(key, items, ctx, args):
    """The discriminator's output map averaged over each image (higher = "real")."""
    import torch
    from torch.utils.data import DataLoader
    D = ctx["discs"][key]
    dev, out = ctx["device"], []
    with torch.no_grad():
        for b in DataLoader(DiscInputs(items, D["res"]), batch_size=min(args.batch, 64), num_workers=args.workers):
            s = D["model"](b.to(dev)) if key == "d_b" else D["model"](b[1].to(dev), b[0].to(dev), b[2].to(dev))
            out.append(s.float().mean((1, 2, 3)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def disc_auc(real, fake):
    """ROC AUC of the scores, real photos labelled 1 and the set's images 0 (flaw_check.auc, Mann-Whitney), and its
    distance from 0.5."""
    from .flaw_check import auc
    a = auc(np.r_[real, fake], [True] * len(real) + [False] * len(fake)) if len(real) and len(fake) else None
    return a, (None if a is None else abs(a - 0.5))


def tiny_sources(args):
    """{Tiny ImageNet image stem: path}: the clean originals the GAN / diffusion sets were made from."""
    from .data import tiny_from_index
    train, tune = tiny_from_index(args.index)
    return {Path(p).stem: str(p) for p, _ in train + tune}


def camera_items(df, idx, ctx, args):
    """(path, clean original, camera) for the rows idx of a camera-style set whose clean source (from the image name,
    <tiny stem>_v<k>.jpg) and camera (index_train.csv's capture / light / iso / shutter / aperture) are known."""
    import re
    if "tiny_sources" not in ctx:
        try:
            ctx["tiny_sources"] = tiny_sources(args)
        except (FileNotFoundError, SystemExit):
            ctx["tiny_sources"] = {}
    out = []
    for i in idx:
        row = df.iloc[int(i)]
        clean = ctx["tiny_sources"].get(re.sub(r"_v\d+$", "", Path(row.path).stem))
        cam = es_camera(row) if "capture" in df else None
        if clean and cam:
            out.append((row.path, clean, cam))
    return out


def ref_disc_scores(key, ref, R, ctx, args):
    """Scores of the reference's fixed sample, once per (discriminator, reference); (scores, note)."""
    cache = R.setdefault("disc", {})
    if key not in cache:
        if key == "d_b":
            cache[key] = (disc_scores(key, [str(p) for p in R["pr_paths"]], ctx, args), "")
        elif R["cameras"] is None:
            cache[key] = (None, f"n/a ({REFS[ref]} photos have no clean source/settings)")
        else:
            items = [(str(p), *R["cameras"][stored_path(p)]) for p in R["pr_paths"]
                     if R["cameras"].get(stored_path(p), (None, None))[1] is not None]
            cache[key] = ((disc_scores(key, items, ctx, args), "") if items
                          else (None, f"n/a (no {REFS[ref]} photo with a clean original and settings)"))
    return cache[key]


def discriminators(name, df, sp, ref, R, ctx, args, memo):
    """d_b_auc, d_gan1_auc (and their distance from 0.5, n, note) of the set's fixed sample vs the reference's. memo:
    the set's own scores, shared by both references."""
    out = {}
    for key in DISCS:
        D = ctx["discs"][key]
        n, note, a, dist = 0, "", None, None
        if isinstance(D, str):
            note = D
        elif key == "d_gan1" and style_of(name) != "camera-style":
            note = NO_CAMERA
        else:
            real, note = ref_disc_scores(key, ref, R, ctx, args)
            if real is not None:
                if key not in memo:
                    items = [str(df.path.iloc[int(i)]) for i in sp] if key == "d_b" else camera_items(df, sp, ctx, args)
                    memo[key] = disc_scores(key, items, ctx, args) if items else None
                if memo[key] is None:
                    note = NO_CAMERA
                else:
                    a, dist = disc_auc(real, memo[key])
                    n = len(memo[key])
        out.update({f"{key}_auc": a, f"{key}_auc_dist": dist, f"n_{key}": n, f"{key}_note": note})
    return out


class Labelled:
    """Photos as row 1a sees them: the file, resized to 224 and normalised the ImageNet way (data.make_transform)."""

    def __init__(self, paths):
        from .data import make_transform
        self.paths, self.tf = paths, make_transform(224)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB"))


def object_correct(paths, labels, args, ctx):
    """Per image: is the pretrained ResNet-50's top-1 among the 200 Tiny classes the set's label?"""
    import torch
    from torch.utils.data import DataLoader
    if "object" not in ctx:
        ctx["object"] = object_model(ctx["device"])
    preds = []
    with torch.no_grad():
        for x in DataLoader(Labelled(paths), batch_size=128, num_workers=args.workers):
            preds.append(ctx["object"](x.to(ctx["device"])).argmax(1).cpu().numpy())
    preds = np.concatenate(preds) if preds else np.zeros(0, int)
    return preds == np.asarray(labels, int)


def ratio(correct):
    return 100.0 * float(np.mean(correct)) if len(correct) else None


# --------------------------------------------------------------------------
# Realism vs usefulness
# --------------------------------------------------------------------------
def parse_mean_std(v):
    """'45.2 ± 1.1' -> (45.2, 1.1); '45.2' -> (45.2, None); '' -> (None, None)."""
    v = str(v).strip()
    if not v or v in ("nan", "-"):
        return None, None
    parts = [p.strip() for p in v.split("±")]
    return float(parts[0]), (float(parts[1]) if len(parts) > 1 else None)


def read_results(path):
    """{row: {es_test_auto, es_test_auto_std, vizwiz, vizwiz_std}} for TRAIN_ROWS from baseline_results.csv."""
    from .collect import METRICS
    col = {k: c for c, k in METRICS}
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    out = {}
    for row, _, _ in TRAIN_ROWS:
        hit = df[df.Experiment == row]
        if not len(hit):
            continue
        r = hit.iloc[0]
        es = parse_mean_std(r.get(col["es_test_auto"], ""))
        vz = parse_mean_std(r.get(col["vizwiz"], ""))
        out[row] = {"model": r.get("Model", ""), "es_test_auto": es[0], "es_test_auto_std": es[1],
                    "vizwiz": vz[0], "vizwiz_std": vz[1]}
    return out


def realism_vs_accuracy(results, acc, pooled):
    """One line per training row: the extra data's distances (pooled over parts) and the row's accuracy."""
    out = []
    for row, label, sets in TRAIN_ROWS:
        have = [s for s in sets if s in results and "error" not in results[s]]
        line = {"row": row, "extra": label, "sets": sets, "measured": have,
                "note": ("several parts together; distances on their images pooled" if len(sets) > 1 else ""),
                **dict.fromkeys(("model", "es_test_auto", "es_test_auto_std", "vizwiz", "vizwiz_std")),
                **acc.get(row, {})}
        if len(sets) > 1 and have:
            line["distances"] = pooled.get(row, {})
            if len(have) < len(sets):
                line["note"] += f"; only {', '.join(have)} measured"
        elif have:
            line["distances"] = {ref: {k: results[have[0]]["refs"][ref].get(k) for k in ("fid", "kid", "clip_kid")}
                                 if results[have[0]]["refs"].get(ref) else None for ref in REFS}
        else:
            line["distances"] = {}
        out.append(line)
    return out


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def f1(v):
    return "n/a" if v is None else f"{v:.1f}"


def f2(v):
    return "n/a" if v is None else f"{v:.2f}"


def f3(v):
    return "n/a" if v is None else f"{v:.3f}"


def pct(v):
    return "n/a" if v is None else f"{100 * v:+.0f}%"


def count(v):
    return "n/a" if not v else f"{v:,}"


def pm(m, s, fmt=f1):
    return "n/a" if m is None else fmt(m) + ("" if s is None else f" ± {fmt(s)}")


def ordered(results):
    """Set names: clean_tiny first, then camera-style, BLV-style, other; each group in run order."""
    return [n for st in STYLES for n in results if results[n]["style"] == st]


FID_NOTE = ("FID is biased upward when a side has fewer than ~2,000 images (VizWiz val has {n}), so compare the "
            "sets with each other, not with published FID values.")


def disc_cell(m, key):
    """'0.734 (0.234)': AUC and its distance from 0.5, or the reason it is n/a."""
    if m.get(f"{key}_auc") is None:
        return m.get(f"{key}_note") or "n/a"
    return f"{f3(m[f'{key}_auc'])} ({f3(m[f'{key}_auc_dist'])})"


def main_table(results, ref, ref_n):
    L = [f"## Against {REFS[ref]} ({ref_n:,} photos)" if ref_n else f"## Against {REFS[ref]} (not available)", "",
         "| Set | n | FID | Precision | Recall | Discriminator AUC, D_B (distance from 0.5) | "
         "Discriminator AUC, GAN 1 (distance from 0.5) |", "|---|---:|---:|---:|---:|---:|---:|"]
    last = None
    for name in ordered(results):
        r = results[name]
        if r["style"] != last:
            L.append(f"| **{r['style']}** | | | | | | |")
            last = r["style"]
        if "error" in r:
            L.append(f"| {name} | n/a | {r['error']} | | | | |")
            continue
        m = r["refs"].get(ref) or {}
        L.append(f"| {name} | {r['n']:,} | {f1(m.get('fid'))} | {f3(m.get('precision'))} | {f3(m.get('recall'))} | "
                 f"{disc_cell(m, 'd_b')} | {disc_cell(m, 'd_gan1')} |")
    return L


def report_md(rep):
    results, ref_n, args = rep["results"], rep["reference_n"], rep["args"]
    L = ["# Realism and usefulness of every extra training set", "",
         f"Every image centre-cropped and shrunk to {args['res']} px. "
         + ("All images of each set." if args["n"] <= 0 else f"A random {args['n']:,} images per set (seed "
                                                             f"{args['seed']}).")
         + f" Precision / recall and the discriminator AUCs on a fixed sample of at most {args['n_pr']:,} images per "
           f"set. Real photos: VizWiz val {count(ref_n.get('vizwiz'))}, ES tune measured half "
           f"{count(ref_n.get('es'))} (never a test photo). How to read every column: README.md. KID, CLIP-KID and "
           "object kept: metrics.csv.", "",
         "Lower FID = closer to real; precision / recall higher = better; discriminator AUC: a trained GAN "
         "discriminator's score, real photos = 1 vs the set's images = 0; 0.5 = it can't tell the set from real "
         "(better), 1.0 = always can; in brackets the distance from 0.5. D_B is the CycleGAN's: its own set "
         "(cyclegan_vizwiz_p2) was trained to fool it, so that set's D_B AUC is optimistic. GAN 1's needs each "
         "image's clean original and camera settings: camera-style sets vs ES photos only.", "",
         FID_NOTE.format(n=f"{ref_n['vizwiz']:,}" if ref_n.get("vizwiz") else "n/a"), ""]
    for ref in REFS:
        L += main_table(results, ref, ref_n.get(ref)) + [""]

    L += ["## Extras: brightness and sharpness", "",
          "Medians over the set's images and the real photos; W = Wasserstein distance between the distributions "
          "(lower = closer). Brightness = mean luminance (0-1); log sharpness = log10 variance of the Laplacian.", "",
          "| Set | Style | Reference | n real | Brightness set / real | W brightness | Log sharpness set / real | "
          "W log sharpness |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for name in ordered(results):
        r = results[name]
        for ref in REFS:
            m = (r.get("refs") or {}).get(ref)
            if not m:
                continue
            L.append(f"| {name} | {r['style']} | {REFS[ref]} | {ref_n[ref]:,} | "
                     f"{f3(m['brightness_median'])} / {f3(m['brightness_median_real'])} | {f3(m['w_brightness'])} | "
                     f"{f2(m['log_sharpness_median'])} / {f2(m['log_sharpness_median_real'])} | "
                     f"{f3(m['w_log_sharpness'])} |")

    L += ["", "## Realism vs accuracy (ResNet-50 rows trained with each set)", "",
          f"Accuracy from {rep['results_csv']}" + ("" if rep["accuracy_found"] else " (not found: accuracy n/a)")
          + "; mean ± std over seeds. Distances of a row that trained on several parts together are on the parts' "
            "images pooled.", "",
          "| Row | Extra data | Sets | FID VizWiz | FID ES | ES-test auto % | VizWiz % (55) | Note |",
          "|---|---|---|---:|---:|---:|---:|---|"]
    for line in rep["realism_vs_accuracy"]:
        d = line["distances"]
        v, e = d.get("vizwiz") or {}, d.get("es") or {}
        L.append(f"| {line['row']} | {line['extra']} | {', '.join(line['sets']) or '-'} | {f1(v.get('fid'))} | "
                 f"{f1(e.get('fid'))} | {pm(line.get('es_test_auto'), line.get('es_test_auto_std'))} | "
                 f"{pm(line.get('vizwiz'), line.get('vizwiz_std'))} | {line['note']} |")

    hand = [n for n in ordered(results) if results[n].get("per_flaw")]
    if hand:
        L += ["", "## Hand-coded sets per flaw", "",
              "Each flaw's images (single flaw; stacked flaws together as \"two flaws\") against the VizWiz val photos "
              "with that quality flag (clean = flagged none, two flaws = two or more flags; camera = the measured ES "
              f"photos). FID cell: value (gap closed vs clean_tiny to the same photos). n/a: fewer than "
              f"{args['min_real']} photos on a side; FID only from {args['fid_min']} photos on both sides. KID, "
              "CLIP-KID and object kept per flaw: per_set/<name>/<name>.json.", ""]
        for name in hand:
            L += [f"### {name}", "",
                  "| Flaw | n set | n real | FID | Precision | Recall | Brightness set / real (W) | "
                  "Log sharpness set / real (W) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for g in FLAW_GROUPS:
                m = results[name]["per_flaw"].get(g)
                if m is None:
                    continue
                if m.get("na"):
                    L.append(f"| {g} | {m['n_set']:,} | {m['n_real']} | n/a | n/a | n/a | n/a | n/a |")
                    continue
                L.append(f"| {g} | {m['n_set']:,} | {m['n_real']} | {f1(m['fid'])} ({pct(m['fid_gap'])}) | "
                         f"{f3(m['precision'])} | {f3(m['recall'])} | {f3(m['brightness_median'])} / "
                         f"{f3(m['brightness_median_real'])} ({f3(m['w_brightness'])}) | "
                         f"{f2(m['log_sharpness_median'])} / {f2(m['log_sharpness_median_real'])} "
                         f"({f3(m['w_log_sharpness'])}) |")
            L.append("")
    L += ["Figures: figures/distances.png, discriminator.png, precision_recall.png, realism_vs_accuracy.png, "
          "examples.png.", ""]
    return "\n".join(L)


def readme_md(rep):
    a, ref_n, rc, dd = rep["args"], rep["reference_n"], rep["real_counts"], rep["discriminators"]
    sets = "\n".join(f"- {n} ({r['style']}): {r['path']}, {r.get('n', 0):,} images" + (f" ({r['error']})"
                                                                                       if "error" in r else "")
                     for n, r in rep["results"].items())
    return "\n".join([
        "# realism_report: how to read it", "",
        f"Made by `python -m baselines.realism_report` (git {rep['git']}) on {rep['date']}. "
        f"Took {rep['seconds'] / 60:.1f} min.", "",
        "## Files", "",
        "- report.md: the tables (one per real reference: FID, precision, recall, the two discriminator AUCs; "
        "extras; realism vs accuracy; per flaw for hand-coded sets)",
        "- metrics.csv: one row per (set, reference) with every number, KID, CLIP-KID and object kept included; "
        "metrics.json: the same plus every setting",
        "- figures/: distances (FID), discriminator, precision_recall, realism_vs_accuracy, examples",
        "- per_set/<name>/: each set's own numbers (.md, .json); features/: cached features (reruns reuse them)", "",
        "## The sets", "", "Measured:", "", sets, "",
        *(["Skipped (--skip-missing):", "", *[f"- {s['name']} ({s['path']}): {s['why']}" for s in rep["skipped"]], ""]
          if rep["skipped"] else ["Nothing skipped.", ""]),
        *(["Default sets not on the machine (not measured):", "",
           *[f"- {d['name']}: {d['path']}" for d in rep["defaults_not_found"]], ""]
          if rep["defaults_not_found"] else []),
        "camera-style = imitate ImageNet-ES camera photos (gan_es_*, diff_es_*); BLV-style = imitate photos taken by "
        "blind and low-vision people (hand_*, cyclegan_vizwiz_p2, diff_vizwiz_p2); clean_tiny = the reference row.", "",
        "## The real photos (never a test photo)", "",
        f"- VizWiz: VizWiz-Classification photos with split == \"val\" in vizwiz_flaw_split.csv "
        f"({ref_n.get('vizwiz') or 'n/a'}). VizWiz test photos and fit photos are never used.",
        f"- ES: the measured half (by scene id) of the ImageNet-ES tune scenes, {ref_n.get('es') or 'n/a'} photos. "
        "es-test is never used.",
        f"- Precision / recall and the discriminator AUCs use a fixed sample of at most {a['n_pr']:,} of them "
        f"(vizwiz {rc.get('vizwiz_sample') or 'n/a'}, es {rc.get('es_sample') or 'n/a'}). Nothing is trained or "
        "fitted on any real photo here: the discriminators come trained.", "",
        "## The metrics", "",
        "- **FID** (lower = closer to real): Frechet distance between Gaussians fitted to Inception pool features "
        "(pytorch-fid's InceptionV3, 2048-d) of all the set's images and all the measured real photos. "
        + FID_NOTE.format(n=f"{ref_n['vizwiz']:,}" if ref_n.get("vizwiz") else "n/a"),
        f"- **KID x1000** (lower = closer): unbiased MMD^2 with a cubic polynomial kernel on the same features, mean ± "
        f"std over {a['kid_subsets']} random subsets (half the smaller side, at most 1,000). Less biased by sample "
        "size than FID.",
        "- **CLIP-KID x1000** (lower = closer): the same KID on CLIP ViT-B-32 (openai) image features: less tied to "
        "ImageNet's classes than Inception, so fairer when the objects differ (Tiny ImageNet vs VizWiz).",
        "- **Gap closed** (higher = better): (clean_tiny's distance - the set's distance) / clean_tiny's distance, "
        "to the same real photos. 100% = as close as the real photos; 0% = no closer than clean Tiny ImageNet; "
        "negative = further away than clean photos.",
        f"- **Precision / recall** (Kynkaanniemi et al. 2019, k={a['k']}, Inception features; higher = better): "
        "precision = share of the set's images inside the real photos' manifold (they look like plausible real "
        "photos); recall = share of the real photos inside the set's manifold (the set covers the real variety). "
        f"On at most {a['n_pr']:,} images of each side, both cut to the smaller size.",
        "- **Discriminator AUC** (0.5 = can't tell the set from real, better; 1.0 = always can; also given as the "
        "distance from 0.5): a trained GAN discriminator scores every image of the fixed sample (the mean of its "
        "output map; higher = \"real\"), and the ROC AUC is taken with the real photos labelled 1 and the set's "
        "images 0. The discriminators are fixed judges, loaded from model/last.pt of their GAN configs "
        "(generation.gan.common.checkpoint), never trained here. Each sees images as it did in training "
        "(generation.gan.train): at the training resolution (train.res), resized on the short side and "
        "centre-cropped, scaled to [-1, 1].",
        f"  - **D_B** ({dd['d_b']}): the CycleGAN's discriminator of real VizWiz photos (ImageDiscriminator), used "
        "for every set and both references. **The CycleGAN was trained to fool D_B, so its own set "
        "(cyclegan_vizwiz_p2) gets an optimistic D_B AUC**: compare it with the other sets with that in mind.",
        f"  - **GAN 1** ({dd['d_gan1']}): the camera GAN's PatchDiscriminator, which judges a photo together with its "
        "clean original (centre-cropped, shrunk to 64 px and upscaled, as the generator gets it) and its camera "
        "settings (generation.gan.settings.condition; auto-exposure = light + auto flag). Only for camera-style sets "
        "(their clean Tiny ImageNet source from the image name, the settings from index_train.csv) against the ES "
        "photos (their clean original and settings from the ES index); every other set and the VizWiz reference: "
        f"\"{NO_CAMERA}\". GAN 1's generator was trained to fool it too, so the gan_es sets' GAN 1 AUC is "
        "optimistic in the same way.",
        "  - A missing or unreadable checkpoint skips that metric (n/a, with the reason); the rest still runs.",
        "- **Extras**: median brightness (mean luminance, 0-1) and median log10 sharpness (variance of the Laplacian) "
        "of the set and of the real photos, and the Wasserstein distance between their distributions (lower = "
        "closer).",
        "- **Object kept** (higher = better): top-1 accuracy (%) of the pretrained ResNet-50 (ImageNet weights, no "
        "fine-tuning, its 1,000 scores cut to the 200 Tiny classes as row 1a is scored) on the set's sample with the "
        "set's own labels. Compare with clean_tiny: a large drop means the damage or generation lost the object.",
        "- **Realism vs accuracy**: ES-test auto and VizWiz (55 classes) accuracy of the ResNet-50 row trained with "
        "the set (14a no extra data, 19a 90k clean copies = clean_tiny, 15a the GAN parts together, 16a the "
        "diffusion parts together, 20a / 21a / 22a hand_v1 / v2 / v3), from baseline_results.csv. A row that trained "
        "on several parts together has its distances measured on the parts' images pooled.",
        f"- **Per flaw** (hand-coded sets): the same on each flaw's images vs VizWiz val photos with that quality "
        "flag; "
        f"n/a when a side has fewer than {a['min_real']} photos; FID from {a['fid_min']} on both sides.", "",
        "## Settings", "", "```", json.dumps(a, indent=2), "```", ""])


CSV_COLS = ["set", "style", "reference", "path", "n", "n_real", "fid", "fid_gap", "kid", "kid_std", "kid_gap",
            "clip_kid", "clip_kid_std", "clip_kid_gap", "precision", "recall", "n_pr", "d_b_auc", "d_b_auc_dist",
            "n_d_b", "d_b_note", "d_gan1_auc", "d_gan1_auc_dist", "n_d_gan1", "d_gan1_note",
            "brightness_median", "brightness_median_real", "w_brightness",
            "log_sharpness_median", "log_sharpness_median_real", "w_log_sharpness", "object_kept", "n_object",
            "train_row", "train_row_note", "es_test_auto", "es_test_auto_std", "vizwiz_acc", "vizwiz_acc_std"]


def csv_rows(rep):
    out = []
    for name in ordered(rep["results"]):
        r = rep["results"][name]
        row, note = train_row_of(name)
        acc = rep["accuracy"].get(row, {})
        for ref in REFS:
            m = (r.get("refs") or {}).get(ref) or {}
            out.append({"set": name, "style": r["style"], "reference": ref, "path": r["path"], "n": r.get("n"),
                        "n_real": rep["reference_n"].get(ref), **{k: m.get(k) for k in CSV_COLS if k in m},
                        "object_kept": r.get("object_kept"), "n_object": r.get("n_object"), "train_row": row,
                        "train_row_note": note, "es_test_auto": acc.get("es_test_auto"),
                        "es_test_auto_std": acc.get("es_test_auto_std"), "vizwiz_acc": acc.get("vizwiz"),
                        "vizwiz_acc_std": acc.get("vizwiz_std")})
    return pd.DataFrame(out, columns=CSV_COLS)


def set_md(name, r, rep):
    L = [f"# {name} ({r['style']})", "", f"{r['path']}: {r.get('n', 0):,} images.", ""]
    if "error" in r:
        return "\n".join(L + [r["error"], ""])
    for ref in REFS:
        L += main_table({name: r}, ref, rep["reference_n"].get(ref)) + [""]
    if r.get("per_flaw"):
        L += [f"Per flaw: report.md and {name}.json."]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _clean_axes(ax, grid="y"):
    ax.grid(axis=grid, color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figures(rep, samples, refs, folder):
    plt = _plt()
    folder.mkdir(parents=True, exist_ok=True)
    res = {n: r for n, r in rep["results"].items() if "error" not in r}
    names = ordered(res)
    x = np.arange(len(names))
    live = [ref for ref in REFS if rep["reference_n"].get(ref)]

    def val(n, ref, k):
        v = (res[n]["refs"].get(ref) or {}).get(k)
        return np.nan if v is None else v

    # distances (FID; KID and CLIP-KID are in metrics.csv)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(names)), 4))
    w = 0.8 / max(1, len(live))
    for j, ref in enumerate(live):
        ax.bar(x + (j - (len(live) - 1) / 2) * w, [val(n, ref, "fid") for n in names], w * 0.92,
               color=REF_COLOR[ref], label=f"vs {REFS[ref]}")
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=8)
    ax.set_title("FID (lower = closer to real)", fontsize=10)
    _clean_axes(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "distances.png", dpi=130)
    plt.close(fig)

    # discriminator AUC
    fig, axes = plt.subplots(1, max(1, len(live)), figsize=(max(6, 0.8 * len(names)) * max(1, len(live)), 4),
                             squeeze=False)
    for ax, ref in zip(axes[0], live or ["vizwiz"], strict=False):
        for j, key in enumerate(DISCS):
            ax.bar(x + (j - 0.5) * 0.4, [val(n, ref, f"{key}_auc") for n in names], 0.37, color=DISC_COLOR[key],
                   label=DISCS[key][0])
        ax.axhline(0.5, color="#444", lw=1, ls="--")
        ax.text(len(names) - 0.5, 0.51, "0.5 = can't tell", ha="right", va="bottom", fontsize=8, color="#444")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(x, names, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"Discriminator AUC vs {REFS[ref]} (closer to 0.5 = more realistic)", fontsize=10)
        _clean_axes(ax)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(folder / "discriminator.png", dpi=130)
    plt.close(fig)

    # precision / recall
    fig, axes = plt.subplots(1, max(1, len(live)), figsize=(5.5 * max(1, len(live)), 4.6), squeeze=False)
    for ax, ref in zip(axes[0], live or ["vizwiz"], strict=False):
        for n in names:
            p, r = val(n, ref, "precision"), val(n, ref, "recall")
            if np.isnan(p):
                continue
            ax.scatter(r, p, s=60, color=STYLE_COLOR[res[n]["style"]], edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(n, (r, p), xytext=(5, 4), textcoords="offset points", fontsize=8)
        for st in STYLES:
            if any(res[n]["style"] == st for n in names):
                ax.scatter([], [], color=STYLE_COLOR[st], label=st)
        ax.set_xlabel("recall (covers the real variety)")
        ax.set_ylabel("precision (looks like real)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Precision vs recall, vs {REFS[ref]}", fontsize=10)
        _clean_axes(ax, "both")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "precision_recall.png", dpi=130)
    plt.close(fig)

    # realism vs accuracy
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    drawn = 0
    lines = rep["realism_vs_accuracy"]
    for line in sorted(lines, key=lambda ln: not ln["sets"]):     # points first, then the no-extra-data line
        y, ys = line.get("vizwiz"), line.get("vizwiz_std")
        if y is None:
            continue
        xv = ((line["distances"] or {}).get("vizwiz") or {}).get("fid")
        if not line["sets"]:
            ax.axhline(y, color="#444", lw=1, ls="--")
            ax.text(ax.get_xlim()[0], y, f" {line['row']} (no extra data)", va="bottom", fontsize=8, color="#444")
            drawn += 1
            continue
        if xv is None:
            continue
        ax.errorbar(xv, y, yerr=ys, fmt="o", ms=8, color="#257de0", mec="white", mew=1.5, elinewidth=1, zorder=3)
        ax.annotate(f"{line['row']} {line['extra']}", (xv, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
        drawn += 1
    if not drawn:
        ax.text(0.5, 0.5, "no accuracy or FID yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("FID vs VizWiz val (lower = more realistic)")
    ax.set_ylabel("VizWiz accuracy % (55 classes)")
    ax.set_title("Realism vs usefulness (ResNet-50 rows)", fontsize=10)
    _clean_axes(ax, "both")
    fig.tight_layout()
    fig.savefig(folder / "realism_vs_accuracy.png", dpi=130)
    plt.close(fig)

    examples_png(samples, refs, folder / "examples.png", rep["args"]["seed"])


def examples_png(samples, refs, path, seed, per=8):
    from PIL import Image, ImageDraw
    rows = [(n, imgs) for n, imgs in samples.items()]
    for ref, label in (("vizwiz", "real VizWiz val"), ("es", "real ES tune")):
        if refs.get(ref) is not None:
            rows.append((label, refs[ref]["pr_imgs"]))
    if not rows:
        Image.new("RGB", (200, 40), "white").save(path)
        return
    t, pad, left = 64, 3, 130
    canvas = Image.new("RGB", (left + per * (t + pad), 6 + len(rows) * (t + pad)), "white")
    d = ImageDraw.Draw(canvas)
    for r, (label, imgs) in enumerate(rows):
        y = 6 + r * (t + pad)
        d.text((6, y + t // 2 - 6), label, fill="black")
        idx = np.random.default_rng([seed, 40, r]).permutation(len(imgs))[:per]
        for j, i in enumerate(idx):
            canvas.paste(Image.fromarray(imgs[i]).resize((t, t), Image.NEAREST), (left + j * (t + pad), y))
    canvas.save(path)


# --------------------------------------------------------------------------
def measure_set(name, csv, df, args, ctx, refs, clean, log):
    """Every metric of one set (df: set_table) against both references (clean: clean_tiny's results, for gap
    closed)."""
    from .flaw_check import load_many
    paths = list(df.path)
    feats = cached(name if args.n <= 0 else f"{name}_n{args.n}_s{args.seed}", paths, args, ctx, log)
    sp = pick(len(df), args.n_pr, args.seed, 30)
    imgs = load_many([paths[i] for i in sp], args.res, max(1, args.workers))
    correct = object_correct([paths[i] for i in sp], df.label.iloc[sp], args, ctx)
    r = {"path": csv or "tiny_imagenet train", "style": style_of(name), "n": len(df), "n_object": int(len(sp)),
         "object_kept": ratio(correct), "refs": {}}
    g_set = gaussian(feats["inception"])
    memo = {}                                          # the set's discriminator scores, shared by both references
    for ref, R in refs.items():
        if R is None:
            r["refs"][ref] = None
            continue
        m = distances(feats, R["feats"], args, g_set, R["gaussian"])
        gaps(m, m if name == "clean_tiny" else (clean["refs"][ref] if clean else None))
        m.update(pr(feats["inception"][sp], R["feats"]["inception"][R["pr_idx"]], args))
        m.update(discriminators(name, df, sp, ref, R, ctx, args, memo))
        m.update(extras(feats, R["feats"]))
        r["refs"][ref] = m
    flaws = df.flaw.astype(str).tolist()
    if name.startswith("hand_") and any(flaws):
        r["per_flaw"] = per_flaw(feats, flaws, sp, correct, args, refs, clean)
    log(f"{name}: {len(df):,} images, " + ", ".join(
        f"{ref} FID {f1(m['fid'])} D_B AUC {f3(m['d_b_auc'])} GAN 1 AUC {f3(m['d_gan1_auc'])}"
        for ref, m in r["refs"].items() if m) + f", object kept {f1(r['object_kept'])}")
    return r, feats, imgs, paths


def sub(feats, idx):
    return {k: v[idx] for k, v in feats.items()}


def group_real(refs, g):
    """The real photos (feature dict) a flaw group is compared with, or None."""
    if g == "camera":
        return refs["es"]["feats"] if refs.get("es") else None
    if refs.get("vizwiz") is None:
        return None
    return sub(refs["vizwiz"]["feats"], refs["vizwiz"]["groups"][g])


def group_metrics(a, b, args):
    if b is None or min(len(a["inception"]), len(b["inception"])) < args.min_real:
        return {"na": True}
    m = distances(a, b, args)
    if min(len(a["inception"]), len(b["inception"])) < args.fid_min:
        m["fid"] = None
    ia, ib = pick(len(a["inception"]), args.n_pr, args.seed, 51), pick(len(b["inception"]), args.n_pr, args.seed, 52)
    m.update(pr(a["inception"][ia], b["inception"][ib], args))
    m.update(extras(a, b))
    return m


def per_flaw(feats, flaws, sp, correct, args, refs, clean):
    out = {}
    sgroups = set_groups(flaws)
    in_sample = {int(i): k for k, i in enumerate(sp)}
    for g in FLAW_GROUPS:
        idx = sgroups[g]
        b = group_real(refs, g)
        n_real = 0 if b is None else len(b["inception"])
        a = sub(feats, idx)
        m = group_metrics(a, b, args)
        if not m.get("na"):
            gaps(m, clean["per_flaw_ref"].get(g) if clean else None)
        kept = [correct[in_sample[int(i)]] for i in idx if int(i) in in_sample]
        m.update(n_set=int(len(idx)), n_real=int(n_real), object_kept=ratio(kept), n_object=len(kept))
        out[g] = m
    return out


def git_hash():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    d = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout
    return (r.stdout.strip() or "?") + ("+dirty" if d.strip() else "")


def pooled_distances(results, names_by_row, args, ctx, refs, log):
    """For rows that trained on several parts together: distances on the parts' features pooled (from the cache)."""
    out = {}
    for row, _, sets in TRAIN_ROWS:
        have = [s for s in sets if s in names_by_row and "error" not in results[s]]
        if len(sets) < 2 or not have:
            continue
        feats = [cached(names_by_row[s][0], names_by_row[s][1], args, ctx, log) for s in have]
        pooled = {k: np.concatenate([f[k] for f in feats]) for k in feats[0]}
        g = gaussian(pooled["inception"])
        out[row] = {ref: distances(pooled, R["feats"], args, g, R["gaussian"]) if R else None
                    for ref, R in refs.items()}
    return out


def default_sets():
    """(found, not found): the default sets whose index_train.csv exists, and the others."""
    found, absent = [], []
    for name, d in DEFAULT_SETS.items():
        (found if resolve_data_path(f"{d}/index_train.csv").exists() else absent).append((name, f"{d}/index_train.csv"))
    return found, absent


def preflight(todo, args, log):
    """Everything checked before any feature is computed: each set's CSV and images, each reference's photos. Returns
    (tables, references, skipped); a missing set or reference stops the run unless --skip-missing."""
    tables, skipped = {}, []
    for name, csv in todo:
        try:
            df = set_table(csv, args)
            problem = missing_files(list(df.path)) if len(df) else "no images"
        except (FileNotFoundError, OSError, KeyError, SystemExit) as e:
            problem = str(e) or type(e).__name__
        if problem:
            skipped.append({"name": name, "path": csv or "tiny_imagenet train", "why": problem})
        else:
            tables[name] = df
    refs = reference_paths(args)
    for ref, r in refs.items():
        if isinstance(r, str):
            skipped.append({"name": f"reference {REFS[ref]}", "path": ref, "why": r})
    if skipped and not args.skip_missing:
        raise SystemExit("Missing on this machine (nothing was measured):\n" + "\n".join(
            f"  {s['name']} ({s['path']}): {s['why']}" for s in skipped)
            + "\nFix the paths, or rerun with --skip-missing to measure the rest (README.md lists what was skipped).")
    for s in skipped:
        log(f"SKIPPED {s['name']} ({s['path']}): {s['why']}")
    return tables, {k: (v if isinstance(v, dict) else None) for k, v in refs.items()}, skipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", help="name=<index_train.csv> (relative to the data root or absolute); "
                                             "default: every set listed above that exists")
    p.add_argument("--n", type=int, default=0, help="images per set for FID / KID: 0 = all (default)")
    p.add_argument("--n-pr", type=int, default=2000, help="the fixed sample for precision / recall, the "
                                                          "discriminator AUCs and object kept (and at most this many "
                                                          "real photos)")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--kid-subsets", type=int, default=100)
    p.add_argument("--cyclegan-config", default="configs/generate/cyclegan_vizwiz.yaml",
                   help="the CycleGAN whose D_B (model/last.pt) judges every set")
    p.add_argument("--gan-es-config", default="configs/generate/gan_es_v2.yaml",
                   help="GAN 1, whose D (model/last.pt) judges the camera-style sets")
    p.add_argument("--min-real", type=int, default=20, help="per flaw: n/a when a side has fewer photos")
    p.add_argument("--fid-min", type=int, default=100, help="per flaw: FID only when both sides have this many")
    p.add_argument("--results", help="baseline results CSV (default <data root>/runs/baselines/baseline_results.csv)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-clean-tiny", action="store_true", help="leave out the clean Tiny ImageNet row")
    p.add_argument("--skip-missing", action="store_true", help="skip a missing set or reference (listed in "
                                                               "README.md) instead of stopping before the start")
    p.add_argument("--device")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--out", help="folder (default <data root>/runs/baselines/realism_report)")
    args = p.parse_args(argv)
    if args.sets:
        sets = [s.split("=", 1) for s in args.sets]
        if any(len(s) != 2 for s in sets):
            raise SystemExit("--sets takes name=<index_train.csv>")
        absent = []
    else:
        sets, absent = default_sets()
    todo = ([] if args.no_clean_tiny else [("clean_tiny", None)]) + [tuple(s) for s in sets]
    set_seed(args.seed)
    from camawaremoe.utils.device import pick_device
    out = Path(args.out) if args.out else runs_dir() / "realism_report"
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"out": out, "device": pick_device(args.device)}
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    log(f"device {ctx['device']}, {args.res} px")
    print("Sets found:\n" + "\n".join(f"  {n:20s} {style_of(n):13s} {c or 'tiny_imagenet train (index)'}"
                                        for n, c in todo), flush=True)
    if absent:
        print("Default sets not on this machine (not measured):\n" + "\n".join(f"  {n:20s} {c}" for n, c in absent),
              flush=True)
    tables, refs, skipped = preflight(todo, args, log)
    todo = [(n, c) for n, c in todo if n in tables]
    ctx["discs"] = {"d_b": load_discriminator("d_b", args.cyclegan_config, ctx["device"]),
                    "d_gan1": load_discriminator("d_gan1", args.gan_es_config, ctx["device"])}
    for key, D in ctx["discs"].items():
        log(f"{DISCS[key][0]}: " + (D if isinstance(D, str) else f"{D['path']} ({D['res']} px)"))
    reference_features(refs, args, ctx, log)
    for R in refs.values():
        if R is not None:
            R["gaussian"] = gaussian(R["feats"]["inception"])
    if refs.get("vizwiz"):
        refs["vizwiz"]["groups"] = real_groups(refs["vizwiz"])
    ref_n = {k: (len(v["paths"]) if v else None) for k, v in refs.items()}

    results, samples, clean, names = {}, {}, None, {}
    for name, csv in todo:
        t = time.time()
        r, feats, imgs, paths = measure_set(name, csv, tables.pop(name), args, ctx, refs, clean, log)
        results[name], samples[name] = r, imgs
        names[name] = (name if args.n <= 0 else f"{name}_n{args.n}_s{args.seed}", paths)
        if name == "clean_tiny":
            clean = r
            clean["per_flaw_ref"] = {g: group_metrics(feats, group_real(refs, g), args) for g in FLAW_GROUPS}
        log(f"{name} done in {time.time() - t:.0f}s")
    if clean is not None:
        clean.pop("per_flaw_ref", None)

    results_csv = Path(args.results) if args.results else runs_dir() / "baseline_results.csv"
    acc = read_results(results_csv)
    pooled = pooled_distances(results, names, args, ctx, refs, log)
    rc = {f"{ref}_sample": len(R["pr_idx"]) for ref, R in refs.items() if R is not None}
    discs = {k: (D if isinstance(D, str) else D["path"]) for k, D in ctx["discs"].items()}
    rep = {"args": vars(args), "git": git_hash(), "date": time.strftime("%Y-%m-%d %H:%M"), "reference_n": ref_n,
           "real_counts": rc, "discriminators": discs, "results": results, "results_csv": str(results_csv),
           "accuracy_found": bool(acc),
           "accuracy": acc, "realism_vs_accuracy": realism_vs_accuracy(results, acc, pooled),
           "styles": {n: r["style"] for n, r in results.items()}, "skipped": skipped,
           "defaults_not_found": [{"name": n, "path": c} for n, c in absent]}
    figures(rep, samples, refs, out / "figures")
    rep["seconds"] = time.time() - t0
    for name, r in results.items():
        folder = out / "per_set" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
        (folder / f"{name}.md").write_text(set_md(name, r, rep))
    csv_rows(rep).to_csv(out / "metrics.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(rep, indent=2) + "\n")
    md = report_md(rep)
    (out / "report.md").write_text(md)
    (out / "README.md").write_text(readme_md(rep))
    print(md)
    log(f"Wrote {out}")


if __name__ == "__main__":
    main()
