import json
from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader

from camawaremoe.data.datasets import get_dataset, shutter_label, split_of
from camawaremoe.data.transforms import build_transform

T2I = {"name": "fake_t2i", "kind": "synthetic", "runs": ["synthetic/fake_t2i"]}
I2I = {"name": "fake_i2i", "kind": "synthetic", "runs": ["synthetic/fake_i2i"]}
VIZWIZ = {"name": "vizwiz_cls", "kind": "vizwiz_cls", "images": "vizwiz/images",
          "ground_truth": "vizwiz/classification/ground_truth.json"}
ES = {"name": "es", "kind": "imagenet_es", "root": "imagenet_es", "splits": ["es-test"], "modes": ["param_control"]}
EVAL = build_transform({"input_size": 32, "resize": 36}, train=False)


def items(cfg, split):
    return get_dataset(cfg, split, EVAL).items


def test_split_of_is_fixed_and_roughly_90_5_5():
    assert split_of("abc") == split_of("abc")
    counts = Counter(split_of(f"run:{i}") for i in range(20000))
    assert 0.88 < counts["train"] / 20000 < 0.92 and 0.04 < counts["test"] / 20000 < 0.06


def test_synthetic_splits_hold_every_kept_image_once(fake_data):
    paths = [it.path for split in ("train", "val", "test") for it in items(T2I, split)]
    assert len(paths) == len(set(paths)) == 120  # 3 classes x 40 kept; the rejected image is left out


def test_img2img_source_photos_never_span_two_splits(fake_data):
    split_of_file = {it.path.name: split for split in ("train", "val", "test") for it in items(I2I, split)}
    rows = [json.loads(line) for line in (fake_data["root"] / "synthetic/fake_i2i/metadata.jsonl").open()]
    splits_per_source = {}
    for r in rows:
        splits_per_source.setdefault(r["source_id"], set()).add(split_of_file[r["file"].split("/")[-1]])
    assert len(splits_per_source) == 12 and all(len(s) == 1 for s in splits_per_source.values())


def test_img2img_flaws_are_the_majority_votes(fake_data):
    flaws = {tuple(it.meta["source_flaws"]) for split in ("train", "val", "test") for it in items(I2I, split)}
    assert flaws == {(), ("BLR",)}  # BLR votes run 0-4: flagged at 3 and 4 only


def test_loader_gives_images_targets_and_indices(fake_data):
    dataset = get_dataset(T2I, "train", build_transform({"input_size": 32}, train=True))
    images, targets, index = next(iter(DataLoader(dataset, batch_size=4)))
    assert images.shape == (4, 3, 32, 32) and targets.dtype == torch.int64
    assert [dataset.items[i].labels[0] for i in index] == targets.tolist()


def test_vizwiz_cls_keeps_every_label_and_flag(fake_data):
    vizwiz = items(VIZWIZ, "test")
    assert len(vizwiz) == 6 and sum(len(it.labels) == 2 for it in vizwiz) == 3
    assert vizwiz[0].meta["flaws"] == ["BLR"]
    with pytest.raises(ValueError, match="test set only"):
        items(VIZWIZ, "train")


def test_vizwiz_cls_refuses_when_images_are_missing(fake_data):
    next((fake_data["root"] / "vizwiz/images/test").glob("*.jpg")).unlink()
    with pytest.raises(FileNotFoundError, match="1 VizWiz-Classification images missing"):
        items(VIZWIZ, "test")


def test_imagenet_es_keeps_our_classes_with_readable_camera_values(fake_data):
    es = items(ES, "test")
    assert len(es) == 2  # auto_exposure left out by modes; n99999999 isn't one of ours
    assert {(it.meta["iso"], it.meta["shutter"]) for it in es} == {(250, "1/4"), (16000, "1/1000")}


def test_shutter_label():
    assert (shutter_label(1 / 60), shutter_label(1 / 1250), shutter_label(0.4)) == ("1/60", "1/1250", "0.4s")


def test_synthetic_without_filter_explains(fake_data):
    with pytest.raises(FileNotFoundError, match="apply the filter"):
        items({"name": "x", "kind": "synthetic", "runs": ["synthetic/missing"]}, "train")
