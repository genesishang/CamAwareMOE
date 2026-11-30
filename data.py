"""Datasets for the MobileNet baseline.

Every dataset returns (image_tensor, label, info). `info` is a dict of
extra columns that evaluate.predict keeps for grouping results, e.g. the
flaw type or the camera settings. Settings that are unknown are NaN, with
has_settings = 0, so the MoE router can later learn to work without them.

Tiny-ImageNet  (training data)
    Only its train folder is used: 500 images per class, split 450 for
    training and 50 held out for checking progress. We never use its val
    folder.

ImageNet-ES  (test data)
    data/.../ImageNet-ES/<split>/<kind>/<light>/param_<k>/<wnid>/<photo>.JPEG
    split = es-val or es-test, kind = param_control (manual settings) or
    auto_exposure. The class is the wnid folder. For manual photos, ISO /
    shutter / aperture come from the settings grid CSVs in the ES repo.

Team index (the default since the split fix)
    data/index/tiny_imagenet.csv and data/index/imagenet_es.csv, made by
    Genesis's camera-moe/build_index.py. They fix every split for the team:
      Tiny role train (450/class) / tune (50/class, held-out check)
      ES es-val scenes: role train (800 scenes) / tune (200 scenes, validation)
      ES es-test scenes: role test (headline test = capture auto, 10,000 photos)
    Old behaviour (tiny_split + folder scanning) is kept as an option.
"""
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from augment import GEOMETRIC_FLAWS, random_camera, random_flaw
from class_names import TINY_WNIDS

CLASS_INDEX = {w: i for i, w in enumerate(TINY_WNIDS)}
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NAN = float("nan")


def make_transform(img_size=224, train=False):
    """Resize to the model's input size and normalize like ImageNet.

    Training adds a random horizontal flip and a small random crop.
    """
    steps = [transforms.Resize((img_size, img_size), antialias=True)]
    if train:
        steps = [transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), antialias=True),
                 transforms.RandomHorizontalFlip()]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def blank_info():
    return {"flaw": "clean", "iso": NAN, "shutter": NAN, "aperture": NAN, "has_settings": 0, "light": "",
            "path": ""}


# --------------------------------------------------------------------------
# Tiny-ImageNet with systematic augmentation
# --------------------------------------------------------------------------
def tiny_split(root, per_class_train=450, seed=0):
    """Return (train_items, holdout_items), lists of (path, label).

    The split is fixed by the seed, so every run (and every teammate) uses
    the same 450 / 50 images per class.
    """
    train, hold = [], []
    for wnid in TINY_WNIDS:
        files = sorted(Path(root, "train", wnid, "images").glob("*.JPEG"))
        if not files:
            raise FileNotFoundError(f"No images for {wnid} under {root}/train. Is --tiny-root right?")
        random.Random(f"{seed}-{wnid}").shuffle(files)
        lab = CLASS_INDEX[wnid]
        train += [(f, lab) for f in files[:per_class_train]]
        hold += [(f, lab) for f in files[per_class_train:]]
    return train, hold


class TinyAugmented(Dataset):
    """Tiny-ImageNet images with optional hand-coded damage.

    mode:
      "clean"   no damage
      "flaws"   one of the six VizWiz-style flaws (or clean, p_clean)
      "camera"  simulated ISO / shutter / aperture (or clean, p_clean)
      "mixed"   clean with p_clean, else flaw or camera, half and half
      "geometric"  one of framing / rotation / obscured (or clean, p_clean)
    fixed=True gives each image the same damage every epoch (use this for
    held-out checks); fixed=False draws new damage every time (training).
    source is copied into info["source"] ("tiny", or "extra" for extra images).
    """

    def __init__(self, items, mode="clean", transform=None, p_clean=0.2,
                 flaw_weights="uniform", grid_settings=False, fixed=False, seed=0, source="tiny"):
        assert mode in ("clean", "flaws", "camera", "mixed", "geometric"), mode
        self.items, self.mode, self.transform, self.source = items, mode, transform, source
        self.p_clean, self.flaw_weights = p_clean, flaw_weights
        self.grid_settings, self.fixed, self.seed = grid_settings, fixed, seed

    def __len__(self):
        return len(self.items)

    def _rng(self, idx):
        if self.fixed:
            return np.random.default_rng([self.seed, idx])
        # Drawn from numpy's global generator, which PyTorch seeds in every
        # DataLoader worker from torch's seed, so --seed makes runs repeatable.
        return np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        info = blank_info()
        info.update(path=str(path), source=self.source)
        rng = self._rng(idx)

        kind = self.mode
        if kind == "mixed":
            kind = "clean" if rng.random() < self.p_clean else ("flaws" if rng.random() < 0.5 else "camera")
            p_clean = 0.0
        else:
            p_clean = self.p_clean

        if kind == "flaws":
            img, info["flaw"] = random_flaw(img, rng, p_clean, self.flaw_weights)
        elif kind == "geometric":
            img, info["flaw"] = random_flaw(img, rng, p_clean, "uniform", GEOMETRIC_FLAWS)
        elif kind == "camera" and rng.random() >= p_clean:
            img, s = random_camera(img, rng, grid=self.grid_settings)
            info.update(flaw="camera", iso=s["iso"], shutter=s["shutter"],
                        aperture=s["aperture"], has_settings=1, light=s.get("light") or "")

        if self.transform is not None:
            img = self.transform(img)
        return img, label, info


# --------------------------------------------------------------------------
# ImageNet-ES photos
# --------------------------------------------------------------------------
def parse_shutter(text):
    """Camera shutter notation -> seconds: '1/160' -> 0.00625, '0"4' -> 0.4."""
    text = text.strip()
    if "/" in text:
        num, den = text.split("/")
        return float(num) / float(den)
    return float(text.replace('"', "."))


def load_settings_grid(es_repo, split):
    """param_k -> {iso, shutter, aperture} for manual photos.

    es-val used a 4x4x4 grid (64 settings), es-test a 3x3x3 grid (27).
    """
    name = "grid-options-4x4x4.csv" if split == "es-val" else "grid-options-3x3x3.csv"
    path = Path(es_repo, "settings", name)
    if not path.exists():
        return {}
    grid = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            grid[f"param_{int(float(row['idx']))}"] = {
                "iso": float(row["iso"]), "shutter": parse_shutter(row["ss"]),
                "aperture": float(row["aperture"].lstrip("f"))}
    return grid


class ImageNetES(Dataset):
    """ImageNet-ES photos from one split/kind, e.g. es-test/auto_exposure."""

    def __init__(self, es_root, split="es-test", kind="auto_exposure", transform=None, es_repo=None):
        base = Path(es_root, split, kind)
        self.items = []
        for path in sorted(base.rglob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            parts = path.relative_to(base).parts      # (light, param_k, wnid, file)
            if len(parts) < 4 or parts[-2] not in CLASS_INDEX:
                continue
            self.items.append((path, CLASS_INDEX[parts[-2]], parts[0], parts[1]))
        if not self.items:
            raise FileNotFoundError(f"No ImageNet-ES photos found under {base}")
        self.transform, self.split, self.kind = transform, split, kind
        self.grid = load_settings_grid(es_repo, split) if (es_repo and kind == "param_control") else {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, light, param = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        info = blank_info()
        info.update(flaw=self.kind, light=light, param=param, scene=path.stem, path=str(path))
        s = self.grid.get(param)
        if s:
            info.update(iso=s["iso"], shutter=s["shutter"], aperture=s["aperture"], has_settings=1)
        return img, label, info


# --------------------------------------------------------------------------
# Team index (Genesis's build_index.py): fixed splits for everyone
# --------------------------------------------------------------------------
INDEX_DIR = Path(__file__).resolve().parent / "data" / "index"


def read_index(name, index_dir=INDEX_DIR):
    """Load data/index/<name>.csv (tiny_imagenet or imagenet_es) as a DataFrame."""
    import pandas as pd
    path = Path(index_dir, f"{name}.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with Genesis's camera-moe/build_index.py "
                                "(see scripts/build_index.sh).")
    df = pd.read_csv(path)
    if "wnid" in df:  # our class order must be the team's class order
        bad = df[df.wnid.map(CLASS_INDEX) != df.label]
        if len(bad):
            raise ValueError(f"{path}: {len(bad)} rows whose label differs from class_names.TINY_WNIDS")
    return df


def tiny_from_index(index_dir=INDEX_DIR):
    """(train_items, tune_items) as lists of (path, label), from tiny_imagenet.csv."""
    df = read_index("tiny_imagenet", index_dir)
    items = lambda d: [(Path(p), int(l)) for p, l in zip(d.path, d.label)]  # noqa: E731
    return items(df[df.role == "train"]), items(df[df.role == "tune"])


def _balanced_sample(df, n, seed):
    """n rows spread as evenly as possible over the classes in df (fixed seed).

    A class with fewer rows than its share gives all of them; the missing
    rows come from the other classes. Returns (rows, number of short classes).
    """
    import pandas as pd
    groups = {c: g.sample(frac=1, random_state=seed) for c, g in df.groupby("label")}
    classes = sorted(groups)
    fair = n / len(classes)
    short = sum(len(groups[c]) < fair for c in classes)
    take, left = dict.fromkeys(classes, 0), n
    while left > 0:
        open_ = [c for c in classes if take[c] < len(groups[c])]
        q, r = divmod(left, len(open_))
        for i, c in enumerate(open_):
            add = min(q + (i < r), len(groups[c]) - take[c])
            take[c] += add
            left -= add
    rows = pd.concat([groups[c].iloc[: take[c]] for c in classes])
    return rows, short


def load_extra(csv_paths, n_total=0, seed=0, roots=(), index_dir=INDEX_DIR):
    """Extra pre-generated training images from CSVs in the team index format.

    csv_paths  list of CSVs with columns path, label (0-199, the order of
               data/index/classes.txt), optional role (only role == "train"
               is kept) and optional wnid (used to check the labels).
    n_total    total images over all CSVs, split evenly between them and
               sampled class-balanced with random_state=seed. 0 = all rows.
    roots      [(old, new)]: a path starting with old gets new instead
               (CSVs made on another machine).
    Returns [(csv_path, [(Path, label), ...]), ...]. Raises ValueError /
    FileNotFoundError on a CSV that is too small, wrong labels or missing images.
    """
    import pandas as pd
    wnids = Path(index_dir, "classes.txt").read_text().split()
    class_of = {w: i for i, w in enumerate(wnids)}
    k = len(csv_paths)
    shares = [n_total // k + (i < n_total % k) for i in range(k)] if n_total else [0] * k
    out = []
    for csv_path, share in zip(csv_paths, shares):
        df = pd.read_csv(csv_path)
        missing_cols = {"path", "label"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path}: missing column(s) {sorted(missing_cols)}")
        if "role" in df:
            df = df[df.role == "train"]
        df = df.reset_index(drop=True)
        if not df.label.between(0, len(wnids) - 1).all():
            raise ValueError(f"{csv_path}: labels outside 0-{len(wnids) - 1}")
        if "wnid" in df:
            bad = df[df.wnid.map(class_of) != df.label]
            if len(bad):
                ex = ", ".join(f"{w} has label {l} (expected {class_of.get(w)})"
                               for w, l in zip(bad.wnid[:3], bad.label[:3]))
                raise ValueError(f"{csv_path}: {len(bad)} of {len(df)} rows have a label that does not "
                                 f"match their wnid in classes.txt, e.g. {ex}. Is it a different class numbering?")
        else:
            print(f"WARNING {csv_path}: no wnid column, so the labels can't be checked against classes.txt",
                  flush=True)
        if share:
            if len(df) < share:
                raise ValueError(f"{csv_path}: only {len(df)} training rows, fewer than its share of "
                                 f"--extra-n ({share})")
            n_cls = df.label.nunique()
            df, short = _balanced_sample(df, share, seed)
            if short:
                print(f"{csv_path}: {short} of {n_cls} classes had fewer images than their share "
                      f"({share / n_cls:.1f}); took all of them and filled up from the others", flush=True)
        paths = []
        for p in df.path.astype(str):
            for old, new in roots:
                if p.startswith(old):
                    p = new + p[len(old):]
                    break
            paths.append(Path(p))
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{csv_path}: {len(missing)} of {len(paths)} selected images not found, "
                                    f"e.g. {', '.join(map(str, missing[:5]))}. Use --extra-root OLD=NEW?")
        out.append((csv_path, list(zip(paths, df.label.astype(int)))))
    return out


def es_rows(role, capture=None, index_dir=INDEX_DIR):
    """Rows of imagenet_es.csv with this role (train / tune / test) and capture (manual / auto)."""
    df = read_index("imagenet_es", index_dir)
    df = df[df.role == role]
    if capture is not None:
        df = df[df.capture == capture]
    return df.reset_index(drop=True)


def es_tune_sample(n_manual=2000, n_auto=1000, index_dir=INDEX_DIR, seed=0):
    """A fixed, stratified ~3,000-photo sample of the ES tune scenes (validation).

    Manual photos: the same number from each (light, setting) cell, scenes
    spread evenly. Auto photos: the same from each (light, auto setting) cell.
    Independent of the run's --seed, so every epoch and every run uses the
    exact same photos.
    """
    import pandas as pd
    parts = []
    for capture, n in [("manual", n_manual), ("auto", n_auto)]:
        df = es_rows("tune", capture, index_dir)
        scenes = sorted(df.scene_id.unique())
        random.Random(seed).shuffle(scenes)
        cells = df.groupby(["light", "param_k"])
        per_cell = max(1, round(n / cells.ngroups))
        # Cell c takes the next per_cell scenes in a fixed shuffled order, so
        # consecutive cells use different scenes and every scene is used evenly.
        for c, (_, cell) in enumerate(cells):
            pick = {scenes[(c * per_cell + j) % len(scenes)] for j in range(per_cell)}
            parts.append(cell[cell.scene_id.isin(pick)])
    return pd.concat(parts).reset_index(drop=True)


class ESIndexed(Dataset):
    """ImageNet-ES photos from index rows. Real photos: never augmented.

    info carries the real settings for manual photos (has_settings = 1), and
    the light, setting index, capture type and scene for grouping results.
    """

    def __init__(self, rows, transform=None, downsample=None):
        self.rows = rows.reset_index(drop=True)
        self.transform, self.downsample = transform, downsample

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        img = Image.open(r.path).convert("RGB")
        if self.downsample:
            img = img.resize((self.downsample, self.downsample), Image.BICUBIC)
        if self.transform is not None:
            img = self.transform(img)
        info = blank_info()
        info.update(flaw=f"es_{r.capture}", light=r.light, param=f"param_{int(r.param_k)}",
                    scene=r.scene_id, capture=r.capture, source="es", path=str(r.path))
        if bool(r.has_settings) and not pd_isna(r.iso):
            info.update(iso=float(r.iso), shutter=float(r.shutter), aperture=float(r.aperture),
                        has_settings=1)
        return img, int(r.label), info


def pd_isna(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


class TinyPlusES(Dataset):
    """Tiny-ImageNet (augmented by mode) followed by real ES photos, one index space.

    Index i < len(tiny) is a Tiny image, otherwise an ES photo. Every item
    has the same info keys so batches can mix both.
    """

    def __init__(self, tiny_ds, es_ds):
        self.tiny, self.es = tiny_ds, es_ds

    def __len__(self):
        return len(self.tiny) + len(self.es)

    def __getitem__(self, idx):
        if idx < len(self.tiny):
            img, label, info = self.tiny[idx]
            for k, v in dict(light="", param="", scene="", capture="", source="tiny").items():
                info.setdefault(k, v)
            return img, label, info
        return self.es[idx - len(self.tiny)]


class MixedBatchSampler(torch.utils.data.Sampler):
    """Batches with a fixed share of ES photos: round(batch_size * es_share)
    from ES, the rest from Tiny. Each source is walked in its own shuffled
    order (restarting when used up). An epoch has n_batches batches.
    """

    def __init__(self, n_tiny, n_es, batch_size, es_share, n_batches, seed=0):
        self.n_tiny, self.n_es, self.bs, self.n_batches = n_tiny, n_es, batch_size, n_batches
        self.k_es = int(round(batch_size * es_share)) if n_es else 0
        self.gen = torch.Generator().manual_seed(seed)
        self._orders = {"tiny": iter(()), "es": iter(())}

    def _take(self, src, n):
        size, offset = (self.n_tiny, 0) if src == "tiny" else (self.n_es, self.n_tiny)
        out = []
        while len(out) < n:
            try:
                out.append(next(self._orders[src]) + offset)
            except StopIteration:
                self._orders[src] = iter(torch.randperm(size, generator=self.gen).tolist())
        return out

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = self._take("tiny", self.bs - self.k_es) + self._take("es", self.k_es)
            yield batch


# --------------------------------------------------------------------------
# VizWiz-Classification (test only)
# --------------------------------------------------------------------------
VIZWIZ_FLAGS = ["BLR", "DRK", "BRT", "FRM", "OBS", "ROT", "OTH", "NON"]


def vizwiz_rows(vizwiz_root):
    """VizWiz-Classification photos with at least one Tiny-ImageNet class.

    Labels in ground_truth.json are ImageNet-1K ids; they are mapped to our
    200 Tiny classes and labels outside Tiny are dropped. Returns
    (rows, shared_classes): rows are dicts with path, labels (Tiny ids),
    flags (dict, or None when VizWiz gives none); shared_classes are the
    Tiny ids that appear in any photo (55).
    """
    from class_names import TINY_IN_1K
    import json
    root = Path(vizwiz_root)
    gt = json.load(open(root / "classification" / "ground_truth.json"))
    to_tiny = {k: i for i, k in enumerate(TINY_IN_1K)}
    rows, shared = [], set()
    for name, v in sorted(gt.items()):
        labels = sorted({to_tiny[l] for l in v["labels"] if l in to_tiny})
        if not labels:
            continue
        split = name.split("_")[1]
        rows.append({"path": root / "images" / split / name, "name": name,
                     "labels": labels, "flags": v.get("flaws")})
        shared.update(labels)
    return rows, sorted(shared)


class VizWizCls(Dataset):
    """VizWiz-Classification photos. label = the first Tiny label; all Tiny
    labels are kept in info["labels"] ("3|17") because a guess is right if it
    matches any of them. info["flags"] lists the quality flags ("BLR|FRM"),
    "none" if VizWiz marks no flaw, "unknown" if it gives no flags."""

    def __init__(self, rows, transform=None, downsample=None):
        self.rows, self.transform, self.downsample = rows, transform, downsample

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(r["path"]).convert("RGB")
        if self.downsample:
            img = img.resize((self.downsample, self.downsample), Image.BICUBIC)
        if self.transform is not None:
            img = self.transform(img)
        f = r["flags"]
        if f is None:
            flags = "unknown"
        else:
            on = [k for k in VIZWIZ_FLAGS if k != "NON" and f.get(k)]
            flags = "|".join(on) if on else "none"
        info = blank_info()
        info.update(flaw="vizwiz", labels="|".join(map(str, r["labels"])), flags=flags, scene=r["name"],
                    path=str(r["path"]))
        return img, r["labels"][0], info


def collate(batch):
    """Stack images/labels; keep info as plain Python lists (easier to group)."""
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    info = {k: [b[2][k] for b in batch] for k in batch[0][2]}
    return images, labels, info
