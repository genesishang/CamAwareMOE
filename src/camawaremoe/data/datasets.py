"""The datasets every model trains and is scored on, as configured in configs/data/*.yaml.

A dataset is a list of Items: an image file, its labels (classes in our 200-class order; VizWiz-
Classification images can have several, the first is the training target) and meta, the facts
evaluation can break results down by. Meta values are plain values or lists of flags:

    kind: synthetic    a filtered generation run (or several). Split 90/5/5 by a fixed hash;
                       img2img images by source photo, so a photo never spans two splits.
                       meta: origin (run name), source_flaws (QualityIssues flags with >= 3 of 5 votes)
    kind: vizwiz_cls   VizWiz-Classification, test only. meta: flaws (its quality flags)
    kind: imagenet_es  ImageNet-ES, our 55 overlapping classes, test only.
                       meta: mode, light, iso, shutter ("1/60"), aperture
"""

import hashlib
import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from ..classes import imagenet_indices, load_classes
from ..utils.io import read_jsonl
from ..utils.paths import resolve_data_path

VOTE_MAJORITY = 3  # img2img source flaws: flagged by at least 3 of 5 annotators


@dataclass
class Item:
    path: Path
    labels: list[int]
    meta: dict = field(default_factory=dict)


class ImageDataset(Dataset):
    """Items as (image tensor, training target, index); look up dataset.items[index] for the rest."""

    def __init__(self, name, items, transform):
        self.name, self.items, self.transform = name, items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        image = Image.open(item.path).convert("RGB")
        return self.transform(image), item.labels[0], i


def class_names():
    return [c["name"] for c in load_classes()]


@cache
def _label_of():
    return {idx: i for i, idx in enumerate(imagenet_indices())}


def our_label(imagenet_idx):
    """Position of an ImageNet class in our 200 classes."""
    return _label_of()[imagenet_idx]


def split_of(key, val_frac=0.05, test_frac=0.05):
    """'train', 'val' or 'test' for a key, fixed by its hash."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2**32
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def synthetic_items(cfg, split):
    items = []
    for run in cfg["runs"]:
        folder = resolve_data_path(run)
        rows = read_jsonl(folder / "metadata.jsonl")
        if not rows:
            raise FileNotFoundError(f"{folder / 'metadata.jsonl'} not found: apply the filter to this run first.")
        for r in rows:
            if not r["kept"]:
                continue
            group = f"source:{r['source_id']}" if r.get("source_id") else f"{folder.name}:{r['id']}"
            if split_of(group, cfg.get("val_frac", 0.05), cfg.get("test_frac", 0.05)) != split:
                continue
            flaws = [k for k, votes in (r.get("source_flaws") or {}).items() if votes >= VOTE_MAJORITY]
            meta = {"origin": folder.name, "source_flaws": flaws}
            items.append(Item(folder / r["file"], [our_label(r["imagenet_idx"])], meta))
    return items


def vizwiz_cls_items(cfg, split):
    if split != "test":
        raise ValueError("VizWiz-Classification is a test set only")
    images = resolve_data_path(cfg["images"])
    truth = resolve_data_path(cfg["ground_truth"])
    if not truth.exists():
        raise FileNotFoundError(f"{truth} not found: download VizWiz (scripts/download_vizwiz.sh).")
    items = []
    for name, entry in sorted(json.loads(truth.read_text()).items()):
        split_dir = name.split("_")[1]  # VizWiz_val_00005256.jpg -> val
        labels = [our_label(i) for i in entry["labels"]]
        flaws = [k for k, flagged in entry["flaws"].items() if flagged]
        items.append(Item(images / split_dir / name, labels, {"flaws": flaws}))
    missing = [it.path.name for it in items if not it.path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} VizWiz-Classification images missing (e.g. {missing[0]}). They come "
                                "from VizWiz train, val and test: check with scripts/download_vizwiz.sh --status.")
    return items


def shutter_label(seconds):
    """1/60 s -> '1/60'; 0.4 s -> '0.4s'."""
    return f"1/{round(1 / seconds)}" if seconds < 0.3 else f"{seconds:g}s"


def imagenet_es_items(cfg, split):
    from .imagenet_es import scan

    if split != "test":
        raise ValueError("ImageNet-ES is used as a test set only")
    root = resolve_data_path(cfg["root"])
    items = []
    for r in scan(root, splits=tuple(cfg["splits"]), ours_only=True):
        if r["mode"] not in cfg["modes"]:
            continue
        meta = {"mode": r["mode"], "light": r["light"], "iso": r["iso"], "aperture": r["aperture"],
                "shutter": shutter_label(r["shutter_s"]) if r["shutter_s"] else None}
        items.append(Item(root / r["path"], [r["label"]], meta))
    if not items:
        raise FileNotFoundError(f"No ImageNet-ES images in {root}: run scripts/download_imagenet_es.sh first.")
    return items


KINDS = {"synthetic": synthetic_items, "vizwiz_cls": vizwiz_cls_items, "imagenet_es": imagenet_es_items}


def get_dataset(cfg, split, transform):
    """The dataset a data config describes, for one split: 'train', 'val' or 'test'."""
    return ImageDataset(cfg["name"], KINDS[cfg["kind"]](cfg, split), transform)
