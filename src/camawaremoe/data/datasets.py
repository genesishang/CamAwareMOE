"""The datasets every model trains and is scored on, as configured in configs/data/*.yaml.

A dataset is a list of Items: an image file, its labels (classes in our 200-class order; VizWiz-
Classification images can have several, the first is the training target) and meta, the facts
evaluation can break results down by. Meta values are plain values or lists of flags:

    kind: synthetic    a filtered generation run (or several), or a GAN run (generation.gan). Split
                       90/5/5 by a fixed hash; img2img and GAN images by source photo, so a photo
                       never spans two splits.
                       meta: origin (run name), source_flaws (QualityIssues flags with >= 3 of 5 votes);
                       GAN images with a chosen camera also mode, light, iso, shutter, aperture
    kind: vizwiz_cls   VizWiz-Classification, test only. meta: flaws (its quality flags)
    kind: imagenet_es  ImageNet-ES, our 55 overlapping classes. es-test is test only and used whole;
                       es-val can be trained on: split by source photo with val_frac/test_frac,
                       dropping any source photo that es-test also has.
                       meta: origin, mode, light, iso, shutter ("1/60"), aperture, real_camera
    kind: mix          several data configs stacked (parts: [name, ...], loaded by name). Each image
                       keeps its part's meta, so "origin" tells the parts apart.

Images with meta real_camera (ImageNet-ES) are real camera shots: a degrading train transform
crops and flips them but never adds damage, and gives them unknown (NaN) quality labels.

A data config can set loss_classes: covered, so training computes the loss only over the classes
its training images contain (ImageNet-ES alone covers 55 of 200; see train/loop.py).
"""

import hashlib
import json
from dataclasses import dataclass, field
from functools import cache, lru_cache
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
    """Items as (image tensor, training target, index); look up dataset.items[index] for the rest.
    With a degrading train transform (see transforms.py) each item also carries its quality labels:
    (image tensor, training target, index, quality)."""

    def __init__(self, name, items, transform):
        self.name, self.items, self.transform = name, items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        image = Image.open(item.path).convert("RGB")
        if getattr(self.transform, "per_item", False):   # a Degrade: needs to know which image this is
            out = self.transform(image, key=item_key(item), damage=not item.meta.get("real_camera"),
                                 source_flaws=item.meta.get("source_flaws", ()))
        else:
            out = self.transform(image)
        if isinstance(out, tuple):
            return out[0], item.labels[0], i, out[1]
        return out, item.labels[0], i


def item_key(item):
    """A stable name for an item's image: its path under the data root (the same on every machine),
    or the full path for images elsewhere. Fixed damage is seeded from it, not from list position."""
    try:
        return item.path.resolve().relative_to(resolve_data_path(".").resolve()).as_posix()
    except ValueError:
        return item.path.as_posix()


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
            camera = r.get("camera")
            if camera:  # GAN images made with a chosen camera (generation.gan, gan_es)
                meta.update(mode=camera["mode"], light=camera["light"], iso=camera["iso"],
                            aperture=camera["aperture"],
                            shutter=shutter_label(camera["shutter_s"]) if camera["shutter_s"] else None)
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
        # Some photos have no quality flags ("flaws": null): "unknown", as baselines/index.py does, not "no flaws".
        flags = entry.get("flaws")
        flaws = ["unknown"] if flags is None else [k for k, flagged in flags.items() if flagged]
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
    """es-test: the whole split, for split "test" only. es-val: split by source photo, minus any
    source photo es-test also has, so nothing trained on is ever tested on."""
    splits = tuple(cfg["splits"])
    if "es-test" in splits and (split != "test" or len(splits) > 1):
        raise ValueError("ImageNet-ES es-test is a test set only: train on es-val (configs/data/es_val_train.yaml)")
    root = resolve_data_path(cfg["root"])
    rows = [r for r in _scan(str(root), splits) if r["mode"] in cfg["modes"]]
    if not rows:
        raise FileNotFoundError(f"No ImageNet-ES images for {', '.join(splits)} in {root}: "
                                "run scripts/download_imagenet_es.sh first.")
    if splits == ("es-val",):
        in_test = es_test_photos(root)
        rows = [r for r in rows if r["source_image"] not in in_test
                and split_of(f"es:{r['source_image']}", cfg.get("val_frac", 0.1), cfg.get("test_frac", 0.0)) == split]
    items = []
    for r in rows:
        meta = {"origin": "imagenet_es", "mode": r["mode"], "light": r["light"], "iso": r["iso"],
                "aperture": r["aperture"], "shutter": shutter_label(r["shutter_s"]) if r["shutter_s"] else None,
                "real_camera": True}
        items.append(Item(root / r["path"], [r["label"]], meta))
    return items


@lru_cache(maxsize=8)
def _scan(root, splits):
    """ImageNet-ES rows of our classes, read once per process (a scan walks ~200k files)."""
    from .imagenet_es import scan

    return tuple(scan(root, splits=splits, ours_only=True))


@lru_cache(maxsize=8)
def es_test_photos(root):
    """Source photo names of es-test, from its folder of originals (~1k files), so es-val training
    can leave them out. Refuses unless es-test is fully downloaded: with it missing or half-extracted
    nothing would be left out, and test photos would end up in training."""
    from .imagenet_es import REFERENCE_DIRS

    es_test = root / "es-test"
    if not (es_test / ".complete").exists():
        raise FileNotFoundError(f"{es_test} isn't fully downloaded (no .complete marker). Training on es-val "
                                "needs es-test's photo list to keep test photos out: run "
                                "scripts/download_imagenet_es.sh to finish it.")
    return frozenset(p.stem for p in (es_test / REFERENCE_DIRS["es-test"]).rglob("*.JPEG"))


def mix_items(cfg, split):
    """The parts' items for this split, stacked. A part with nothing for a split (e.g. no test
    slice) adds nothing."""
    items = []
    for part in cfg["parts"]:
        items += KINDS[part["kind"]](part, split)
    return items


def covered_classes(dataset):
    """Sorted labels the dataset's items train on (each item's first label)."""
    return sorted({it.labels[0] for it in dataset.items})


KINDS = {"synthetic": synthetic_items, "vizwiz_cls": vizwiz_cls_items, "imagenet_es": imagenet_es_items,
         "mix": mix_items}


def get_dataset(cfg, split, transform):
    """The dataset a data config describes, for one split: 'train', 'val' or 'test'."""
    return ImageDataset(cfg["name"], KINDS[cfg["kind"]](cfg, split), transform)
