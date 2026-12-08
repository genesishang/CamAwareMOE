"""Do our hand-coded flaws (augment.FLAWS) look like the real flaws in VizWiz photos?

    python -m baselines.flaw_check --n 300 --n-train 1000 --epochs 8 --flaw-version 3     # on the val split
    python -m baselines.flaw_check --res 128 ...                     # compared at 128 px
    python -m baselines.flaw_check --flaw-version 1 --out <folder>   # the old flaws, on the same photos
    python -m baselines.flaw_check --flaw-model <flaw_model.json>    # a candidate version, on val
    python -m baselines.flaw_check --split test --final ...          # the one final measurement (logged)

Needs the calibrate extra (pytorch-fid's Inception): uv sync --extra calibrate. CLIP: open-clip-torch.

The sets, all compared at --res px (64 = the size of our Tiny-ImageNet training images; 128 to see more of the real
photos' detail):
    tiny clean    --n Tiny ImageNet train images
    ours <flaw>   the same images with that flaw, random severity (and a second flaw as the model's p_second
                  says, and pasted into a real scene first as its p_scene says); --flaw-version 1, 2, 3
                  (configs/baselines/flaw_model_v<k>.json) or 4 (configs/baselines/flaw_model.json), or
                  --flaw-model <json>. The flaws are made at 64 px, as in training, and enlarged to --res
    VizWiz <flaw> real VizWiz photos whose quality flags include that flaw (DRK dark, BRT bright, BLR blur,
                  FRM framing, ROT rotation, OBS obscured), at most --n. Centre-cropped to a square and
                  shrunk to --size, as calibrate_flaws.finish does
    VizWiz clean  real VizWiz photos flagged "none", at most --n
VizWiz photos: one split of baselines/index/vizwiz_flaw_split.csv (baselines.flaw_split), --split:
    val   (default) for choosing between versions; never fitted on
    fit   the photos calibrate_flaws fits on (a check of the fit, not a held-out number)
    test  vizwiz_test.csv's photos: only the one final measurement, with --final; every such run is logged to
          <data root>/runs/baselines/test_access.log (time, command, git hash, a hash of the flaw code and configs)

Per flaw:
    KID (FID too when both sets have >= --fid-min photos) on Inception pool features:
        tiny clean vs VizWiz flaw, ours vs VizWiz flaw, the share of that gap ours closes, ours vs VizWiz clean
    the same KID on CLIP image features (ViT-B-32 openai, unnormalised): less tied to ImageNet's classes than
        Inception's, so a fairer check of photos whose objects differ (Tiny ImageNet vs VizWiz)
    precision / recall (Kynkaanniemi et al. 2019, k-NN radii, k=--k) on the same features
    Wasserstein distance of brightness (dark, bright) and log10 sharpness (blur), ours vs tiny clean
    CLIP ViT-B-32 (openai): mean probability of the flaw's prompt among seven prompts
    a small CNN trained only on our flawed photos, tested on VizWiz's real flags (AUC)
Writes to <data root>/runs/baselines/flaw_check/ (--out): flaw_check.md, flaw_check.json, flaw_stats.png,
flaw_examples.png.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wasserstein_distance

from camawaremoe.utils.device import pick_device

from .augment import FLAWS, flaw_model_of, flawed_photo, load_flaw_model, random_flaw
from .calibrate import image_stats, to_tensor
from .common import REPO_ROOT, runs_dir, set_seed
from .data import IMAGENET_MEAN, IMAGENET_STD, tiny_from_index

FLAW_RES = 64      # the flaws are made at the Tiny ImageNet size, as in training
FLAG_OF = {"dark": "DRK", "bright": "BRT", "blur": "BLR", "framing": "FRM", "rotation": "ROT", "obscured": "OBS"}
PROMPTS = {"clean": "a clear, well-lit photo",
           "dark": "a very dark photo",
           "bright": "an overexposed, washed-out photo",
           "blur": "a blurry photo",
           "framing": "a photo where the object is cut off at the edge",
           "rotation": "a rotated, sideways photo",
           "obscured": "a photo with a finger covering the lens"}
# Which statistic each Wasserstein check compares (flaws whose damage a single number captures).
WASSERSTEIN_STAT = {"dark": "brightness", "bright": "brightness", "blur": "log_sharpness"}
# One fixed colour per set (validated categorical palette, light surface).
COLORS = {"ours": "#257de0", "vizwiz": "#f47230", "tiny clean": "#00b894", "vizwiz clean": "#f2a600"}


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
def load_photo(path, size):
    """A photo centre-cropped to a square and shrunk to size x size, as calibrate_flaws.finish does (without its
    JPEG step), so VizWiz photos are not squashed."""
    img = Image.open(path)
    img.draft("RGB", (size * 4, size * 4))   # JPEG: decode at a reduced scale, much faster for big photos
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS if s > size else Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_many(paths, size, workers):
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(lambda p: load_photo(p, size), paths)))


def flawed(base, flaw, seed, fm=None):
    """The flaw on every image, random severity, plus a second flaw and a real scene when the model says so (as in
    training, augment.flawed_photo); image i always gets the same damage for a seed."""
    out = []
    for i, a in enumerate(base):
        rng = np.random.default_rng([seed, FLAWS.index(flaw), i])
        out.append(flawed_photo(Image.fromarray(a), flaw, rng, fm)[0])
    return np.stack([np.asarray(o.convert("RGB"), dtype=np.uint8) for o in out])


def enlarge(arr, res):
    """Images made at their own size, enlarged (bicubic) to res x res for comparing at res."""
    if arr.shape[1] == res:
        return arr
    return np.stack([np.asarray(Image.fromarray(a).resize((res, res), Image.BICUBIC)) for a in arr])


# Files whose content defines the flaws and this check: hashed into the test-access log.
FROZEN = ["baselines/augment.py", "baselines/scene.py", "baselines/flaw_check.py", "baselines/set_check.py",
          "baselines/calibrate_flaws.py", "baselines/flaw_split.py", "configs/baselines/flaw_model.json",
          "configs/baselines/flaw_model_v2.json", "configs/baselines/flaw_model_v3.json"]


def code_hash():
    import hashlib
    h = hashlib.sha256()
    for f in FROZEN:
        p = REPO_ROOT / f
        h.update(f.encode() + (p.read_bytes() if p.exists() else b""))
    return h.hexdigest()[:16]


def log_test_access(argv, script="baselines.flaw_check"):
    """One line per run on the test photos: time, command, git hash (+dirty), hash of the flaw code and configs."""
    import shlex
    import subprocess
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout
    path = runs_dir() / "test_access.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tpython -m {script} {shlex.join(argv)}\t"
            f"git {git.stdout.strip() or '?'}{'+dirty' if dirty.strip() else ''}\tflaw code {code_hash()}\n")
    with open(path, "a") as f:
        f.write(line)
    print(f"Test photos: logged to {path}", flush=True)


def vizwiz_split_rows(split, index):
    """The split's photos (baselines.flaw_split); for test, checked to be exactly vizwiz_test.csv's."""
    from .data import read_index
    from .flaw_split import split_rows
    rows = split_rows(split, index)
    if split == "test":
        assert {r["name"] for r in rows} == set(read_index("vizwiz_test", index).name)
    return rows


def flaw_model_for(args):
    """The FlawModel to check: --flaw-model, else version 1 (built in), 2 or 3 (flaw_model_v<k>.json) or 4
    (flaw_model.json)."""
    if args.flaw_model:
        return load_flaw_model(args.flaw_model)
    return flaw_model_of(args.flaw_version) if args.flaw_version else load_flaw_model()


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def inception_features(arr, device, model=None):
    """pytorch-fid's Inception pool features (2048), as calibrate.fid_score computes them."""
    import torch
    from pytorch_fid.inception import InceptionV3
    model = model or InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(arr), 100):
            out.append(model(to_tensor(arr[i:i + 100]).to(device))[0].squeeze(-1).squeeze(-1).cpu())
    return torch.cat(out).numpy().astype(np.float64), model


class Clip:
    """open_clip ViT-B-32 (openai): softmax over PROMPTS for each image (upscaled to 224 by its preprocess)."""

    def __init__(self, device):
        import open_clip
        import torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        self.model = self.model.to(device).eval()
        self.device = device
        with torch.no_grad():
            tok = open_clip.get_tokenizer("ViT-B-32")(list(PROMPTS.values())).to(device)
            t = self.model.encode_text(tok).float()
            self.text = t / t.norm(dim=-1, keepdim=True)

    def embed(self, arr):
        """Image features (N, 512), not normalised."""
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), 128):
                x = torch.stack([self.preprocess(Image.fromarray(a)) for a in arr[i:i + 128]]).to(self.device)
                out.append(self.model.encode_image(x).float().cpu())
        return torch.cat(out).numpy().astype(np.float64)

    def probs_of(self, feats):
        """Softmax over PROMPTS from embed's features."""
        import torch
        f = torch.from_numpy(feats).float().to(self.device)
        f = f / f.norm(dim=-1, keepdim=True)
        with torch.no_grad():
            return (self.model.logit_scale.exp() * f @ self.text.T).softmax(-1).cpu().numpy()

    def probs(self, arr):
        return self.probs_of(self.embed(arr))


def simple_stats(arr):
    """brightness (mean luminance, 0-1), noise, log10 sharpness (variance of the Laplacian), per image."""
    s = image_stats(arr)
    return {"brightness": s[:, 0], "noise": s[:, 1], "log_sharpness": np.log10(s[:, 2] + 1e-6)}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def kid(a, b, rng, subset=1000, n_subsets=100):
    """Kernel Inception Distance (unbiased MMD^2, cubic polynomial kernel), mean and std over subsets.
    Subsets are half the smaller set (at most `subset`), so the std shows how much the value moves with the
    sample; subsets the size of a whole set would all be the same set (std 0)."""
    m = max(2, min(len(a) // 2, len(b) // 2, subset))
    d = a.shape[1]
    vals = []
    for _ in range(n_subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = ((x @ x.T) / d + 1) ** 3, ((y @ y.T) / d + 1) ** 3, ((x @ y.T) / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def kid_table(feats, get, args, with_fid=False):
    """Per flaw: KID (and FID) tiny clean vs VizWiz flaw, ours vs VizWiz flaw, ours vs VizWiz clean; gap closed."""
    dist = {}
    for f in FLAWS:
        real = get(feats, f"vizwiz {f}")
        d = {}
        for key, a, b in [("tiny_clean_vs_vizwiz", feats["tiny clean"], real),
                          ("ours_vs_vizwiz", feats[f"ours {f}"], real),
                          ("ours_vs_vizwiz_clean", feats[f"ours {f}"], get(feats, "vizwiz clean"))]:
            m, s = kid(a, b, np.random.default_rng([args.seed, 1]), n_subsets=args.kid_subsets)
            ok = with_fid and min(len(a), len(b)) >= args.fid_min
            d[key] = {"kid": m, "kid_std": s, "fid": fid(a, b) if ok else None}
        d["gap_closed_kid"] = gap_closed(d["tiny_clean_vs_vizwiz"]["kid"], d["ours_vs_vizwiz"]["kid"])
        if d["ours_vs_vizwiz"]["fid"] is not None:
            d["gap_closed_fid"] = gap_closed(d["tiny_clean_vs_vizwiz"]["fid"], d["ours_vs_vizwiz"]["fid"])
        dist[f] = d
    return dist


def gap_closed(base, ours):
    """Share of the reference's distance that ours removes (1 = all, < 0 = further than the reference)."""
    return (base - ours) / base if base > 0 else None


def fid(a, b):
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False)))


def precision_recall(real, fake, k, rng):
    """Improved precision and recall (Kynkaanniemi et al. 2019). Each set's manifold is the union of balls
    around its points, radius = distance to the k-th nearest neighbour in the same set. precision = share of
    fake points inside the real manifold; recall = share of real points inside the fake manifold. Both sets
    are cut to the smaller one's size first, since the radii shrink as a set grows."""
    m = min(len(real), len(fake))
    real = real[rng.choice(len(real), m, replace=False)]
    fake = fake[rng.choice(len(fake), m, replace=False)]

    def radii(x):
        return np.sort(cdist(x, x), axis=1)[:, k]   # column 0 is the point itself

    r_real, r_fake = radii(real), radii(fake)
    d = cdist(fake, real)                            # (fake, real)
    precision = float((d <= r_real[None, :]).any(axis=1).mean())
    recall = float((d.T <= r_fake[None, :]).any(axis=1).mean())
    return {"precision": precision, "recall": recall, "n": m}


def auc(scores, positive):
    """ROC AUC (Mann-Whitney); None when one class is missing."""
    positive = np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if not n_pos or not n_neg:
        return None
    r = rankdata(scores)
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------
# Flaw classifier: trained on our photos only, tested on VizWiz's flags
# --------------------------------------------------------------------------
def small_cnn(n_out):
    from torch import nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), *block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, n_out))


def to_input(arr):
    import torch
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (to_tensor(arr) - mean) / std


def train_classifier(images, flaws, epochs, device, seed, log, batch_size=64, lr=1e-3):
    """One sigmoid per flaw (clean = all zeros). Inputs are normalized the ImageNet way, never per image,
    so brightness stays visible. Random horizontal flips; nothing else (other augmentation would add flaws)."""
    import torch
    torch.manual_seed(seed)
    x = to_input(images)
    y = torch.tensor([[float(g in f.split("+")) for g in FLAWS] for f in flaws])   # "blur+framing": both on
    model = small_cnn(len(FLAWS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(x) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        order, total = torch.randperm(len(x), generator=gen), 0.0
        for i in range(0, len(x), batch_size):
            idx = order[i:i + batch_size]
            xb = x[idx]
            flip = torch.rand(len(xb), generator=gen) < 0.5
            xb[flip] = xb[flip].flip(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb.to(device)), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(idx)
        log(f"  classifier epoch {ep + 1}/{epochs}: loss {total / len(x):.3f}")
    return model


def predict(model, images, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 256):
            out.append(torch.sigmoid(model(to_input(images[i:i + 256]).to(device))).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------
def examples_picture(rows, path, per_side=6, zoom=2):
    """rows: [(label, left images, right images)]; columns: left set | right set."""
    t = rows[0][1].shape[1] * zoom
    pad, left, top, gap = 3, 110, 20, 16
    W = left + 2 * per_side * (t + pad) + gap
    H = top + len(rows) * (t + pad)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((left, 4), "ours (hand-coded on Tiny ImageNet)", fill="black")
    d.text((left + per_side * (t + pad) + gap, 4), "real VizWiz photos with that flag", fill="black")
    for r, (label, a, b) in enumerate(rows):
        y = top + r * (t + pad)
        d.text((6, y + t // 2 - 6), label, fill="black")
        for side, arr in enumerate((a, b)):
            for j, img in enumerate(arr[:per_side]):
                x = left + side * (per_side * (t + pad) + gap) + j * (t + pad)
                canvas.paste(Image.fromarray(img).resize((t, t), Image.NEAREST), (x, y))
    canvas.save(path)


def stats_picture(stats, sets, wdist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(WASSERSTEIN_STAT), figsize=(5.2 * len(WASSERSTEIN_STAT), 3.8))
    for ax, (flaw, stat) in zip(axes, WASSERSTEIN_STAT.items(), strict=True):
        series = [("ours", stats[f"ours {flaw}"][stat]),
                  ("vizwiz", stats["vizwiz"][stat][sets[f"vizwiz {flaw}"]]),
                  ("tiny clean", stats["tiny clean"][stat]),
                  ("vizwiz clean", stats["vizwiz"][stat][sets["vizwiz clean"]])]
        lo = min(np.percentile(v, 0.5) for _, v in series)
        hi = max(np.percentile(v, 99.5) for _, v in series)
        bins = np.linspace(lo, hi, 31)
        for name, v in series:
            label = {"ours": f"ours {flaw}", "vizwiz": f"VizWiz {flaw}", "tiny clean": "Tiny clean",
                     "vizwiz clean": "VizWiz clean"}[name]
            ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=COLORS[name],
                    label=f"{label} (n={len(v)})")
        w = wdist[flaw]
        ax.set_title(f"{flaw}: {stat.replace('_', ' ')}\nW(ours, VizWiz) = {w['ours_vs_vizwiz']:.3f}   "
                     f"W(Tiny clean, VizWiz) = {w['tiny_clean_vs_vizwiz']:.3f}", fontsize=10)
        ax.set_xlabel("mean luminance (0-1)" if stat == "brightness" else "log10 variance of the Laplacian")
        ax.set_yticks([])
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=1000, help="photos per set (ours, Tiny clean; VizWiz sets at most)")
    p.add_argument("--n-train", type=int, default=3000, help="our flawed photos to train the flaw classifier on")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--res", "--size", dest="res", type=int, default=64,
                   help="compare at res x res (ours are made at 64, as in training, and enlarged)")
    p.add_argument("--k", type=int, default=3, help="nearest neighbours for precision / recall")
    p.add_argument("--fid-min", type=int, default=500, help="FID only when both sets have at least this many")
    p.add_argument("--kid-subsets", type=int, default=100)
    p.add_argument("--split", choices=("fit", "val", "test"), default="val",
                   help="which VizWiz photos (baselines.flaw_split); test needs --final")
    p.add_argument("--final", action="store_true", help="allow --split test: the one final measurement (logged)")
    p.add_argument("--skip-clip", action="store_true")
    p.add_argument("--flaw-version", type=int, choices=(1, 2, 3, 4),
                   help="1: the old flaws; 2, 3: configs/baselines/flaw_model_v<k>.json; 4: flaw_model.json if it is "
                        "version 4 (default: flaw_model.json, whatever its version)")
    p.add_argument("--flaw-model", help="a flaw model JSON to check instead of --flaw-version (a candidate)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, help="threads for loading photos")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--out", help="report folder (default: <data root>/runs/baselines/flaw_check)")
    args = p.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("--split test is the one final measurement on the photos we report accuracy on: add --final "
                         "only once every choice is frozen. Use --split val to compare versions.")
    fm = flaw_model_for(args)
    if args.split == "test":
        import sys
        log_test_access(sys.argv[1:] if argv is None else list(argv))
    out = Path(args.out) if args.out else runs_dir() / "flaw_check"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    # ---- the photos ----
    tiny_train, _ = tiny_from_index(args.index)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(tiny_train), args.n + args.n_train, replace=False)
    base_paths = [tiny_train[i][0] for i in pick[:args.n]]
    train_paths = [tiny_train[i][0] for i in pick[args.n:]]
    tiny64 = load_many(base_paths, FLAW_RES, args.workers)
    images = {"tiny clean": enlarge(tiny64, args.res)}
    for f in FLAWS:
        images[f"ours {f}"] = enlarge(flawed(tiny64, f, args.seed, fm), args.res)
    log(f"Tiny clean + ours: {args.n} photos each")

    rows = vizwiz_split_rows(args.split, args.index)
    rows = [r for r in rows if r["flags"] not in ("unknown", "")]   # VizWiz gives no flags for its test split
    flag_sets = [set(str(r["flags"]).split("|")) for r in rows]
    images["vizwiz"] = load_many([r["path"] for r in rows], args.res, args.workers)
    log(f"VizWiz: {len(rows)} photos with quality flags (split {args.split})")

    # Indices into images["vizwiz"]: each flaw's photos and the clean ones, at most --n each.
    sets = {}
    for f in FLAWS:
        idx = np.array([i for i, s in enumerate(flag_sets) if FLAG_OF[f] in s])
        sets[f"vizwiz {f}"] = np.sort(rng.choice(idx, min(len(idx), args.n), replace=False))
    idx = np.array([i for i, s in enumerate(flag_sets) if s == {"none"}])
    sets["vizwiz clean"] = np.sort(rng.choice(idx, min(len(idx), args.n), replace=False))
    sizes = {"tiny clean": args.n, **{f"ours {f}": args.n for f in FLAWS}, **{k: len(v) for k, v in sets.items()}}
    log("VizWiz set sizes: " + ", ".join(f"{k.split()[1]} {v}" for k, v in sizes.items() if k.startswith("vizwiz")))

    # ---- per-image features, computed once ----
    feats, model = {}, None
    for name, arr in images.items():
        feats[name], model = inception_features(arr, device, model)
    del model
    log("Inception features done")
    stats = {name: simple_stats(arr) for name, arr in images.items()}

    def get(table, name):
        """A set's rows from a per-image table (VizWiz sets index the VizWiz pool)."""
        if name.startswith("vizwiz "):
            return table["vizwiz"][sets[name]]
        return table[name]

    # ---- KID / FID ----
    dist = kid_table(feats, get, args, with_fid=True)
    log("KID / FID done")

    # ---- precision / recall ----
    pr = {}
    for f in FLAWS:
        real = get(feats, f"vizwiz {f}")
        pr[f] = {"ours": precision_recall(real, feats[f"ours {f}"], args.k, np.random.default_rng([args.seed, 2])),
                 "tiny_clean": precision_recall(real, feats["tiny clean"], args.k,
                                                np.random.default_rng([args.seed, 2]))}
    log("precision / recall done")

    # ---- simple statistics: medians and Wasserstein ----
    stats_sets = {name: {k: (stats["vizwiz"][k][sets[name]] if name.startswith("vizwiz ") else stats[name][k])
                         for k in stats["tiny clean"]} for name in list(sets) + ["tiny clean"]
                  + [f"ours {f}" for f in FLAWS]}
    medians = {name: {k: float(np.median(stats_sets[name][k])) for k in ("brightness", "noise", "log_sharpness")}
               for name in ["tiny clean", "vizwiz clean"] + [f"{s} {f}" for f in FLAWS for s in ("ours", "vizwiz")]}
    wdist = {}
    for f, stat in WASSERSTEIN_STAT.items():
        real = stats_sets[f"vizwiz {f}"][stat]
        wdist[f] = {"stat": stat,
                    "ours_vs_vizwiz": float(wasserstein_distance(stats_sets[f"ours {f}"][stat], real)),
                    "tiny_clean_vs_vizwiz": float(wasserstein_distance(stats_sets["tiny clean"][stat], real))}
    stats_picture(stats, sets, wdist, out / "flaw_stats.png")

    # ---- CLIP: prompt probabilities and KID on its image features ----
    clip, dist_clip = None, None
    if not args.skip_clip:
        model = Clip(device)
        cfeats = {name: model.embed(arr) for name, arr in images.items()}
        probs = {name: model.probs_of(v) for name, v in cfeats.items()}
        del model
        dist_clip = kid_table(cfeats, get, args)
        names = list(PROMPTS)
        clip = {"prompts": PROMPTS, "mean_probs": {}}
        for name in ["tiny clean", "vizwiz clean"] + [f"{s} {f}" for f in FLAWS for s in ("ours", "vizwiz")]:
            clip["mean_probs"][name] = dict(zip(names, get(probs, name).mean(0).astype(float).tolist(), strict=True))
        clip["matching_prompt"] = {
            f: {k: clip["mean_probs"][name][f] for k, name in [("ours", f"ours {f}"), ("vizwiz", f"vizwiz {f}"),
                                                                ("tiny_clean", "tiny clean"),
                                                                ("vizwiz_clean", "vizwiz clean")]}
            for f in FLAWS}
        log("CLIP done")

    # ---- flaw classifier: ours only -> VizWiz flags ----
    train_imgs, train_flaws = [], []
    for i, path in enumerate(train_paths):
        img = Image.fromarray(load_photo(path, FLAW_RES))
        img, f = random_flaw(img, np.random.default_rng([args.seed, 3, i]), p_clean=1 / (len(FLAWS) + 1), fm=fm)
        train_imgs.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        train_flaws.append(f)
    train_imgs = enlarge(np.stack(train_imgs), args.res)
    n_hold = max(1, len(train_imgs) // 7)
    log(f"Classifier: {len(train_imgs) - n_hold} of our photos to train on, {n_hold} held out")
    clf = train_classifier(train_imgs[n_hold:], train_flaws[n_hold:], args.epochs, device, args.seed, log)
    held = predict(clf, train_imgs[:n_hold], device)
    viz = predict(clf, images["vizwiz"], device)
    is_clean = np.array([s == {"none"} for s in flag_sets])
    classifier = {"n_train": len(train_imgs) - n_hold, "n_held_out": n_hold, "epochs": args.epochs,
                  "n_vizwiz": len(rows), "per_flaw": {}}
    for j, f in enumerate(FLAWS):
        has = np.array([FLAG_OF[f] in s for s in flag_sets])
        both = has | is_clean
        classifier["per_flaw"][f] = {
            "ours_held_out_auc": auc(held[:, j], [f in g.split("+") for g in train_flaws[:n_hold]]),
            "vizwiz_auc_vs_rest": auc(viz[:, j], has),
            "vizwiz_auc_vs_clean": auc(viz[both, j], has[both]),
            "n_vizwiz_positive": int(has.sum())}
    log("classifier done")

    # ---- examples ----
    ex = [("clean", images["tiny clean"], images["vizwiz"][sets["vizwiz clean"]])]
    ex += [(f, images[f"ours {f}"], images["vizwiz"][sets[f"vizwiz {f}"]]) for f in FLAWS]
    examples_picture(ex, out / "flaw_examples.png", zoom=max(1, 128 // args.res))

    # ---- report ----
    report = {"args": vars(args), "flaw_model": asdict(fm), "code_hash": code_hash(), "sizes": sizes, "distances": dist,
              "distances_clip": dist_clip,
              "precision_recall": pr, "medians": medians,
              "wasserstein": wdist, "clip": clip, "classifier": classifier, "seconds": time.time() - t0}
    (out / "flaw_check.json").write_text(json.dumps(report, indent=2))
    md = markdown(report, args)
    (out / "flaw_check.md").write_text(md)
    print(md)
    log(f"Wrote {out}")


def markdown(r, args):
    def f3(v):
        return "n/a" if v is None else f"{v:.3f}"

    def pct(v):
        return "n/a" if v is None else f"{100 * v:+.0f}%"

    S = r["sizes"]
    source = {"val": "the val split: never fitted on, used to choose between versions",
              "fit": "the fit split: what calibrate_flaws fits on, so not a held-out number",
              "test": "the test split, vizwiz_test.csv's photos: the one final measurement"}[args.split]
    model = args.flaw_model or f"version {r['flaw_model']['version']}"
    L = ["# Do our hand-coded flaws look like VizWiz's real ones?", "",
         f"All photos compared at {args.res}x{args.res} (ours made at {FLAW_RES} px, as in training). Ours: "
         f"augment.flawed_photo on {args.n} Tiny ImageNet train images "
         f"(random severity), the same images as 'Tiny clean'. Real: VizWiz photos whose quality flags include the "
         f"flaw ({source}), at most {args.n}, centre-cropped to a square. Flaws: {model}. Seed {args.seed}.", ""]
    L += ["| Set | n |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in S.items()]

    L += ["", "## 1. KID / FID on Inception features (lower = closer)", "",
          "KID x 1000 (mean ± std over random half-size subsets). 'Gap closed' = how much of the distance from "
          "clean Tiny to the real "
          "flaw ours removes (100% = as close as possible, negative = further away than clean photos).", "",
          "| Flaw | KID Tiny clean vs VizWiz flaw | KID ours vs VizWiz flaw | Gap closed (KID) "
          "| KID ours vs VizWiz clean | FID Tiny clean vs flaw | FID ours vs flaw |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for f, d in r["distances"].items():
        k = {key: f"{1000 * v['kid']:.1f} ± {1000 * v['kid_std']:.1f}" for key, v in d.items() if isinstance(v, dict)}
        fd = {key: ("n/a" if v["fid"] is None else f"{v['fid']:.1f}") for key, v in d.items() if isinstance(v, dict)}
        L.append(f"| {f} | {k['tiny_clean_vs_vizwiz']} | {k['ours_vs_vizwiz']} | {pct(d['gap_closed_kid'])} | "
                 f"{k['ours_vs_vizwiz_clean']} | {fd['tiny_clean_vs_vizwiz']} | {fd['ours_vs_vizwiz']} |")
    L += ["", f"FID only when both sets have at least {args.fid_min} photos (n/a otherwise); with fewer than 2048 "
          "photos it is biased upward, so compare FIDs only within a row."]
    if r.get("distances_clip"):
        L += ["", "KID on CLIP image features (ViT-B-32 openai, x 1000, lower = closer): less tied to ImageNet's "
              "classes than Inception's.", "",
              "| Flaw | CLIP KID Tiny clean vs VizWiz flaw | CLIP KID ours vs VizWiz flaw | Gap closed (CLIP KID) "
              "| CLIP KID ours vs VizWiz clean |", "|---|---:|---:|---:|---:|"]
        for f, d in r["distances_clip"].items():
            k = {key: f"{1000 * v['kid']:.1f} ± {1000 * v['kid_std']:.1f}" for key, v in d.items()
                 if isinstance(v, dict)}
            L.append(f"| {f} | {k['tiny_clean_vs_vizwiz']} | {k['ours_vs_vizwiz']} | {pct(d['gap_closed_kid'])} | "
                     f"{k['ours_vs_vizwiz_clean']} |")

    L += ["", f"## 2. Precision and recall (Kynkaanniemi et al. 2019, k={args.k}, Inception features)", "",
          "Precision: share of our photos that fall inside the real flawed photos' manifold (look like plausible "
          "real flawed photos). Recall: share of the real flawed photos inside ours' manifold (how much of the real "
          "variety ours cover). Both sets cut to the smaller size (n). Tiny clean is the reference: ours should "
          "beat it.", "",
          "| Flaw | n | Precision ours | Precision Tiny clean | Recall ours | Recall Tiny clean |",
          "|---|---:|---:|---:|---:|---:|"]
    for f, d in r["precision_recall"].items():
        L.append(f"| {f} | {d['ours']['n']} | {f3(d['ours']['precision'])} | {f3(d['tiny_clean']['precision'])} | "
                 f"{f3(d['ours']['recall'])} | {f3(d['tiny_clean']['recall'])} |")

    L += ["", "## 3. Simple statistics", "", "Medians. Brightness = mean luminance (0-1); log sharpness = log10 "
          "variance of the Laplacian (lower = blurrier); noise = std of image minus a blurred copy.", "",
          "| Set | Brightness | Log sharpness | Noise |", "|---|---:|---:|---:|"]
    for name, m in r["medians"].items():
        L.append(f"| {name} | {m['brightness']:.3f} | {m['log_sharpness']:.2f} | {m['noise']:.4f} |")
    L += ["", "Wasserstein distance between the distributions (lower = closer; same units as the statistic):", "",
          "| Flaw | Statistic | W(ours, VizWiz flaw) | W(Tiny clean, VizWiz flaw) |", "|---|---|---:|---:|"]
    for f, w in r["wasserstein"].items():
        L.append(f"| {f} | {w['stat'].replace('_', ' ')} | {w['ours_vs_vizwiz']:.3f} | "
                 f"{w['tiny_clean_vs_vizwiz']:.3f} |")
    L += ["", "Histograms: flaw_stats.png. Examples: flaw_examples.png (left ours, right real)."]

    L += ["", "## 4. CLIP (ViT-B-32, openai weights; images upscaled to 224)", ""]
    if r["clip"] is None:
        L.append("Skipped (--skip-clip).")
    else:
        L += ["Mean probability of the flaw's own prompt, softmax over the seven prompts. Ours should be near the "
              "real flaw's value and above both clean sets.", "",
              "| Flaw | Prompt | Ours | VizWiz flaw | Tiny clean | VizWiz clean |", "|---|---|---:|---:|---:|---:|"]
        for f, m in r["clip"]["matching_prompt"].items():
            L.append(f"| {f} | \"{PROMPTS[f]}\" | {f3(m['ours'])} | {f3(m['vizwiz'])} | {f3(m['tiny_clean'])} | "
                     f"{f3(m['vizwiz_clean'])} |")
        L += ["", f"\"{PROMPTS['clean']}\": Tiny clean {f3(r['clip']['mean_probs']['tiny clean']['clean'])}, "
              f"VizWiz clean {f3(r['clip']['mean_probs']['vizwiz clean']['clean'])}. Full matrix in flaw_check.json."]

    c = r["classifier"]
    L += ["", "## 5. Flaw classifier trained only on our photos, tested on VizWiz's real flags", "",
          f"A small CNN, one sigmoid per flaw, trained {c['epochs']} epochs on {c['n_train']} of our photos (each "
          f"clean or one random flaw). AUC 0.5 = chance. 'Held out' = our own photos it did not train on (did it "
          f"learn the flaw?); 'VizWiz vs rest' = real photos with the flag vs all other flagged-or-clean VizWiz "
          f"photos ({c['n_vizwiz']}); 'VizWiz vs clean' = against VizWiz clean photos only.", "",
          "| Flaw | AUC ours held out | AUC VizWiz vs rest | AUC VizWiz vs clean | VizWiz photos with flag |",
          "|---|---:|---:|---:|---:|"]
    for f, d in c["per_flaw"].items():
        L.append(f"| {f} | {f3(d['ours_held_out_auc'])} | {f3(d['vizwiz_auc_vs_rest'])} | "
                 f"{f3(d['vizwiz_auc_vs_clean'])} | {d['n_vizwiz_positive']} |")
    L += ["", f"Run took {r['seconds'] / 60:.1f} min.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
