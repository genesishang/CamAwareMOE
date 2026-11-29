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
"""
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from augment import random_camera, random_flaw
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
    return {"flaw": "clean", "iso": NAN, "shutter": NAN, "aperture": NAN, "has_settings": 0}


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
    fixed=True gives each image the same damage every epoch (use this for
    held-out checks); fixed=False draws new damage every time (training).
    """

    def __init__(self, items, mode="clean", transform=None, p_clean=0.2,
                 flaw_weights="uniform", grid_settings=False, fixed=False, seed=0):
        assert mode in ("clean", "flaws", "camera", "mixed"), mode
        self.items, self.mode, self.transform = items, mode, transform
        self.p_clean, self.flaw_weights = p_clean, flaw_weights
        self.grid_settings, self.fixed, self.seed = grid_settings, fixed, seed

    def __len__(self):
        return len(self.items)

    def _rng(self, idx):
        if self.fixed:
            return np.random.default_rng([self.seed, idx])
        return np.random.default_rng()

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        info = blank_info()
        rng = self._rng(idx)

        kind = self.mode
        if kind == "mixed":
            kind = "clean" if rng.random() < self.p_clean else ("flaws" if rng.random() < 0.5 else "camera")
            p_clean = 0.0
        else:
            p_clean = self.p_clean

        if kind == "flaws":
            img, info["flaw"] = random_flaw(img, rng, p_clean, self.flaw_weights)
        elif kind == "camera" and rng.random() >= p_clean:
            img, s = random_camera(img, rng, grid=self.grid_settings)
            info.update(flaw="camera", iso=s["iso"], shutter=s["shutter"],
                        aperture=s["aperture"], has_settings=1)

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
        info.update(flaw=self.kind, light=light, param=param, scene=path.stem)
        s = self.grid.get(param)
        if s:
            info.update(iso=s["iso"], shutter=s["shutter"], aperture=s["aperture"], has_settings=1)
        return img, label, info


def collate(batch):
    """Stack images/labels; keep info as plain Python lists (easier to group)."""
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    info = {k: [b[2][k] for b in batch] for k in batch[0][2]}
    return images, labels, info
