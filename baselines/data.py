"""Datasets for the baselines.

Every dataset returns (image_tensor, label, info). `info` is a dict of
extra columns that evaluate.predict keeps for grouping results, e.g. the
flaw type or the camera settings. Settings that are unknown are NaN, with
has_settings = 0, so the MoE router can later learn to work without them.

Splits come from the index (python -m baselines.index, <data root>/baselines/index/):
    Tiny ImageNet  role train (450/class) / tune (50/class, held-out check)
    ImageNet-ES    es-val scenes: role train (4 per class) / tune (1 per class, validation)
                   es-test scenes: role test (headline test = capture auto, 10,000 photos)
    VizWiz         vizwiz_test.csv: VizWiz-Classification photos with a Tiny class (test only)
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from camawaremoe.utils.paths import resolve_data_path

from .augment import GEOMETRIC_FLAWS, random_camera, random_flaw
from .classes import TINY_WNIDS
from .common import index_dir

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


# Damage modes for Tiny ImageNet training images (TinyAugmented, baselines.train --mode).
MODES = ("clean", "flaws", "camera", "mixed", "geometric", "augmix", "augmix+mixed")
# AugMix (Hendrycks et al. 2020) as torchvision has it: severity 3, 3 chains, alpha 1. Only the augmentation, not
# the paper's Jensen-Shannon consistency loss: the loss stays the same for every mode.
AUGMIX = transforms.AugMix()


def blank_info():
    return {"flaw": "clean", "iso": NAN, "shutter": NAN, "aperture": NAN, "has_settings": 0, "light": "",
            "path": ""}


# --------------------------------------------------------------------------
# Tiny-ImageNet with systematic augmentation
# --------------------------------------------------------------------------
class TinyAugmented(Dataset):
    """Tiny-ImageNet images with optional hand-coded damage.

    mode:
      "clean"   no damage
      "flaws"   one of the six VizWiz-style flaws (or clean, p_clean)
      "camera"  simulated ISO / shutter / aperture (or clean, p_clean)
      "mixed"   clean with p_clean, else flaw or camera, half and half
      "geometric"  one of framing / rotation / obscured (or clean, p_clean)
      "augmix"  AugMix (torchvision's, default settings) on every image, none of our damage
      "augmix+mixed"  our "mixed" damage first, then AugMix on top
    fixed=True gives each image the same damage every epoch (use this for
    held-out checks); fixed=False draws new damage every time (training).
    source is copied into info["source"] ("tiny", or "extra" for extra images).
    items are (path, label), or (path, label, settings) for an extra image made with known camera settings
    (load_extra): those go into info, unless the camera sim replaces them.
    """

    def __init__(self, items, mode="clean", transform=None, p_clean=0.2,
                 flaw_weights="uniform", grid_settings=False, fixed=False, seed=0, source="tiny", fm=None):
        assert mode in MODES, mode
        self.fm = fm                       # a FlawModel; None = configs/baselines/flaw_model.json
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
        path, label, *known = self.items[idx]
        img = Image.open(path).convert("RGB")
        info = blank_info()
        info.update(path=str(path), source=self.source)
        if known:   # an extra image made with these camera settings (load_extra)
            info.update(known[0])
        rng = self._rng(idx)

        kind = {"augmix": "clean", "augmix+mixed": "mixed"}.get(self.mode, self.mode)
        if kind == "mixed":
            kind = "clean" if rng.random() < self.p_clean else ("flaws" if rng.random() < 0.5 else "camera")
            p_clean = 0.0
        else:
            p_clean = self.p_clean

        if kind == "flaws":
            img, info["flaw"] = random_flaw(img, rng, p_clean, self.flaw_weights, fm=self.fm)
        elif kind == "geometric":
            img, info["flaw"] = random_flaw(img, rng, p_clean, "uniform", GEOMETRIC_FLAWS, fm=self.fm)
        elif kind == "camera" and rng.random() >= p_clean:
            img, s = random_camera(img, rng, grid=self.grid_settings)
            info.update(flaw="camera", iso=s["iso"], shutter=s["shutter"],
                        aperture=s["aperture"], has_settings=1, light=s.get("light") or "")
        if self.mode.startswith("augmix"):
            # torch's generator, which every DataLoader worker seeds from --seed: repeatable runs. Its own
            # random ops, not one of the six flaws, so info["flaw"] stays what our damage was.
            img = AUGMIX(img)

        if self.transform is not None:
            img = self.transform(img)
        return img, label, info


# --------------------------------------------------------------------------
# The index (python -m baselines.index): fixed splits for everyone
# --------------------------------------------------------------------------
def read_index(name, index=None):
    """<index>/<name>.csv (tiny_imagenet, imagenet_es or vizwiz_test) as a DataFrame, paths made absolute.

    index: the index folder (default <data root>/baselines/index)."""
    import pandas as pd
    path = index_dir(index) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build the index with python -m baselines.index")
    df = pd.read_csv(path)
    if "wnid" in df:  # our class order must be the index's class order
        bad = df[df.wnid.map(CLASS_INDEX) != df.label]
        if len(bad):
            raise ValueError(f"{path}: {len(bad)} rows whose label differs from baselines.classes.TINY_WNIDS")
    for col in ("path", "ref_path"):
        if col in df:
            df[col] = [str(resolve_data_path(p)) if isinstance(p, str) and p else p for p in df[col]]
    return df


def tiny_from_index(index=None):
    """(train_items, tune_items) as lists of (path, label), from tiny_imagenet.csv."""
    df = read_index("tiny_imagenet", index)
    items = lambda d: [(Path(p), int(lab)) for p, lab in zip(d.path, d.label, strict=True)]  # noqa: E731
    return items(df[df.role == "train"]), items(df[df.role == "tune"])


def vizqa_from_index(index=None):
    """(train_items, tune_items) as lists of (path, label): the VizWiz QA photos the teacher labelled
    (vizwiz_qa.csv, python -m baselines.vizwiz_qa; row vizqa, EXPERIMENT_CHOICES.md 18)."""
    try:
        df = read_index("vizwiz_qa", index)
    except FileNotFoundError:
        raise FileNotFoundError("no vizwiz_qa.csv in the index: run python -m baselines.vizwiz_qa first") from None
    items = lambda d: [(Path(p), int(lab)) for p, lab in zip(d.path, d.label, strict=True)]  # noqa: E731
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


SETTING_COLUMNS = ["iso", "shutter", "aperture", "has_settings"]


def camera_columns(camera):
    """A metadata row's camera (generation.gan.settings.sample_camera's format) as iso / shutter (s) / aperture /
    has_settings: known only for manual settings (mode param_control); auto exposure and no camera are unknown."""
    if camera and camera.get("mode") == "param_control" and camera.get("iso") is not None:
        return {"iso": float(camera["iso"]), "shutter": float(camera["shutter_s"]),
                "aperture": float(camera["aperture"]), "has_settings": 1}
    return {"iso": NAN, "shutter": NAN, "aperture": NAN, "has_settings": 0}


def extra_table(source):
    """One extra training set as a DataFrame with path, label (and wnid, role when known).

    source: a CSV in the index format (path, label, optional role / wnid), or a synthetic run folder
    with metadata.jsonl (a FLUX, GAN or diffusion run, e.g. synthetic/diff_es/diff_es_pc150_p0). Labels are taken
    from each row's WordNet id (a VizWiz-class run's labels are mapped through it); rows Tiny has no class for, and
    rows the filter rejected, are left out. Relative sources are tried as given, then under the data root.
    """
    import pandas as pd

    from camawaremoe.classes import load_classes
    from camawaremoe.utils.io import read_jsonl
    path = Path(source)
    if not path.exists():
        path = resolve_data_path(source)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    meta = path / "metadata.jsonl"
    if not meta.exists():
        raise FileNotFoundError(f"{source}: neither a CSV nor a run folder with metadata.jsonl")
    wnid_of = {c["imagenet_idx"]: c["wordnet_id"] for c in load_classes()}
    rows = [r for r in read_jsonl(meta) if r.get("kept", True)]
    # Sets made with generate.classes: tiny carry the wnid; ours-class sets their VizWiz class's ImageNet index.
    df = pd.DataFrame([{"path": str(path / r["file"]), "wnid": r.get("wnid") or wnid_of[r["imagenet_idx"]],
                        "source_id": r.get("source_id"), **camera_columns(r.get("camera"))} for r in rows],
                      columns=["path", "wnid", "source_id", *SETTING_COLUMNS])
    ours = df.wnid.isin(CLASS_INDEX)
    if not ours.all():
        print(f"{source}: {(~ours).sum()} of {len(df)} images are of classes Tiny ImageNet doesn't have; "
              "left out", flush=True)
    df = df[ours].reset_index(drop=True)
    df["label"] = df.wnid.map(CLASS_INDEX).astype(int)
    return df


def load_extra(csv_paths, n_total=0, seed=0, roots=(), index=None):
    """Extra pre-generated training images (see extra_table for what each source can be).

    csv_paths  list of sources: CSVs with columns path, label (0-199, the
               order of classes.txt in the index), optional role (only
               role == "train" is kept) and optional wnid (used to check
               the labels); or synthetic run folders.
    n_total    total images over all sources, split evenly between them and
               sampled class-balanced with random_state=seed. 0 = all rows.
    roots      [(old, new)]: a path starting with old gets new instead
               (CSVs made on another machine). Relative paths are under the data root.
    Returns [(source, [(Path, label), ...]), ...]; an image made with known camera settings is
    (Path, label, {iso, shutter, aperture, has_settings}). Raises ValueError /
    FileNotFoundError on a source that is too small, wrong labels or missing images.
    """
    wnids = (index_dir(index) / "classes.txt").read_text().split()
    class_of = {w: i for i, w in enumerate(wnids)}
    k = len(csv_paths)
    shares = [n_total // k + (i < n_total % k) for i in range(k)] if n_total else [0] * k
    out = []
    for csv_path, share in zip(csv_paths, shares, strict=True):
        df = extra_table(csv_path)
        missing_cols = {"path", "label"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path}: missing column(s) {sorted(missing_cols)}")
        if "role" in df:
            df = df[df.role == "train"]
        if "source_id" in df:  # images made from a held-out Tiny image would leak into the held-out check
            held = {"tiny:" + Path(p).stem for p in read_index("tiny_imagenet", index).query("role == 'tune'").path}
            made_from_held = df.source_id.isin(held)
            if made_from_held.any():
                print(f"{csv_path}: left out {made_from_held.sum()} images made from held-out Tiny images", flush=True)
            df = df[~made_from_held]
        df = df.reset_index(drop=True)
        if not df.label.between(0, len(wnids) - 1).all():
            raise ValueError(f"{csv_path}: labels outside 0-{len(wnids) - 1}")
        if "wnid" in df:
            bad = df[df.wnid.map(class_of) != df.label]
            if len(bad):
                ex = ", ".join(f"{w} has label {lab} (expected {class_of.get(w)})"
                               for w, lab in zip(bad.wnid[:3], bad.label[:3], strict=True))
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
            paths.append(resolve_data_path(p))
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{csv_path}: {len(missing)} of {len(paths)} selected images not found, "
                                    f"e.g. {', '.join(map(str, missing[:5]))}. Use --extra-root OLD=NEW?")
        items = list(zip(paths, df.label.astype(int), strict=True))
        if "has_settings" in df and (df.has_settings == 1).any():
            # the camera settings each image was made with: a third element, read into info (the MoE's router)
            items = [(p, lab, {"iso": float(r.iso), "shutter": float(r.shutter), "aperture": float(r.aperture),
                               "has_settings": 1}) if r.has_settings == 1 else (p, lab)
                     for (p, lab), r in zip(items, df.itertuples(), strict=True)]
        out.append((csv_path, items))
    return out


def es_rows(role, capture=None, index=None):
    """Rows of imagenet_es.csv with this role (train / tune / test) and capture (manual / auto)."""
    df = read_index("imagenet_es", index)
    df = df[df.role == role]
    if capture is not None:
        df = df[df.capture == capture]
    return df.reset_index(drop=True)


def es_tune_sample(n_manual=2000, n_auto=1000, index=None, seed=0):
    """A fixed, stratified ~3,000-photo sample of the ES tune scenes (validation).

    Manual photos: the same number from each (light, setting) cell, scenes
    spread evenly. Auto photos: the same from each (light, auto setting) cell.
    Independent of the run's --seed, so every epoch and every run uses the
    exact same photos.
    """
    import pandas as pd
    parts = []
    for capture, n in [("manual", n_manual), ("auto", n_auto)]:
        df = es_rows("tune", capture, index)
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
    """ImageNet-ES photos from index rows. Real photos: not damaged, unless flaw_rates is given.

    info carries the real settings for manual photos (has_settings = 1), and
    the light, setting index, capture type and scene for grouping results.
    flaw_rates ({flaw: rate}, baselines.es_flaws; training photos only): each photo gets framing / blur / rotation /
    obscured rolled independently, drawn anew every time it is loaded; info["flaw"] is then what it got ("clean",
    "blur+framing", ...) instead of es_<capture>. Its camera settings stay.
    fixed_seed (with flaw_rates): each photo gets the same flaws every time, drawn from (fixed_seed, its index), as
    TinyAugmented's fixed=True (held-out checks, baselines.expert_check).
    """

    def __init__(self, rows, transform=None, downsample=None, flaw_rates=None, fm=None, fixed_seed=None):
        self.rows = rows.reset_index(drop=True)
        self.transform, self.downsample = transform, downsample
        self.flaw_rates, self.fm, self.fixed_seed = flaw_rates, fm, fixed_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        img = Image.open(r.path).convert("RGB")
        if self.downsample:
            img = img.resize((self.downsample, self.downsample), Image.BICUBIC)
        flaw = f"es_{r.capture}"
        if self.flaw_rates is not None:
            from .es_flaws import blv_flaws
            # numpy's global generator, seeded per DataLoader worker from --seed (as TinyAugmented): repeatable
            rng = (np.random.default_rng([self.fixed_seed, idx]) if self.fixed_seed is not None
                   else np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)))
            img, flaw = blv_flaws(img, rng, self.flaw_rates, self.fm)
        if self.transform is not None:
            img = self.transform(img)
        info = blank_info()
        info.update(flaw=flaw, light=r.light, param=f"param_{int(r.param_k)}",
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
def vizwiz_rows(index=None):
    """VizWiz-Classification photos with at least one Tiny ImageNet class, from the index's vizwiz_test.csv.

    Their ImageNet-1K labels were mapped to our 200 Tiny classes and labels outside Tiny dropped.
    Returns (rows, shared_classes): rows are dicts with path, name, labels (Tiny ids) and flags
    ("BLR|FRM", "none" or "unknown"); shared_classes are the Tiny ids that appear in any photo (55).
    """
    df = read_index("vizwiz_test", index)
    rows = [{"path": Path(r.path), "name": r.name, "labels": [int(x) for x in str(r.labels).split(";")],
             "flags": r.flags} for r in df.itertuples()]
    return rows, sorted({x for r in rows for x in r["labels"]})


# Which Tiny classes a run trains and validates on (baselines.train --classes; row unseen, EXPERIMENT_CHOICES.md 16):
#   all        the 200
#   no_vizwiz  the 145 VizWiz doesn't have: the 55 it shares with Tiny are held out, for checking the routing on
#              classes the model never saw
CLASS_SETS = ("all", "no_vizwiz")


def class_subset(classes, index=None):
    """The Tiny ids of a class set (CLASS_SETS), sorted, or None for all 200. The 55 VizWiz classes are the ones
    vizwiz_rows finds, the same list baselines.test limits the VizWiz score to."""
    if classes == "all":
        return None
    if classes != "no_vizwiz":
        raise ValueError(f"unknown class set {classes!r}: one of {', '.join(CLASS_SETS)}")
    shared = set(vizwiz_rows(index)[1])
    return [c for c in range(len(TINY_WNIDS)) if c not in shared]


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
        info = blank_info()
        info.update(flaw="vizwiz", labels="|".join(map(str, r["labels"])), flags=r["flags"], scene=r["name"],
                    path=str(r["path"]))
        return img, r["labels"][0], info


def collate(batch):
    """Stack images/labels; keep info as plain Python lists (easier to group)."""
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    info = {k: [b[2][k] for b in batch] for k in batch[0][2]}
    return images, labels, info
