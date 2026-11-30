"""The shared generation.gan steps on tiny fake data: settings encoding, the index (with its test-photo
exclusions), clean-image loading and class-balanced parts. The diffusion models end to end are in
tests/test_diffusion.py. (The GANs themselves are Genesis's; this repo no longer trains its own.)"""

import json
import random

import numpy as np
import pytest
import yaml
from PIL import Image

from camawaremoe.classes import load_classes
from camawaremoe.data.datasets import split_of
from camawaremoe.utils.io import read_jsonl
from generation.gan import settings as S
from generation.gan.common import load_gan_config

OTHER_WNID = "n99999999"  # a Tiny ImageNet / ImageNet-ES class that isn't ours


def _img(path, size, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture
def gan_data(tmp_path, monkeypatch):
    """A data root with ImageNet-ES es-val (20 source photos x 3 shots + originals, 1 of them also in
    es-test), Tiny ImageNet train (2 of our classes + 1 other, 6 images each), and VizWiz (30 photos; 4
    are VizWiz-Classification test photos and 1 more is a renamed copy of one)."""
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    ours = [c["wordnet_id"] for c in load_classes()[:2]]
    es = tmp_path / "imagenet_es"
    photos = [(ours[k % 2], f"ILSVRC2012_val_{100 + k}") for k in range(20)]
    for seed, (wnid, name) in enumerate(photos):
        _img(es / "es-val/sampled_tin_no_resize" / wnid / f"{name}.JPEG", 64, seed)
        for shot in ("param_control/l1/param_1", "param_control/l5/param_64", "auto_exposure/l1/param_2"):
            _img(es / "es-val" / shot / wnid / f"{name}.JPEG", 80, seed)
    _img(es / "es-test/sampled_tin_no_resize2" / ours[0] / "ILSVRC2012_val_100.JPEG", 64, 0)  # in both splits
    (es / "es-test/.complete").touch()

    for ci, wnid in enumerate([*ours, OTHER_WNID]):
        for k in range(6):
            _img(tmp_path / "tiny_imagenet/train" / wnid / "images" / f"{wnid}_{k}.JPEG", 64, 1000 + ci * 10 + k)

    vz = tmp_path / "vizwiz"
    names = []
    for i in range(30):
        split = ("train", "val", "test")[i % 3]
        names.append(f"VizWiz_{split}_{i:08d}.jpg")
        _img(vz / "images" / split / names[-1], 72, 2000 + i)
    test = names[:4]
    copy = vz / "images/train/VizWiz_train_99999999.jpg"   # same pixels as a test photo, different name
    copy.write_bytes((vz / "images/train" / test[0]).read_bytes())
    (vz / "classification").mkdir(parents=True)
    (vz / "classification/annotations.json").write_text(json.dumps({"images": test}))
    return {"root": tmp_path, "ours": ours, "vizwiz_test": test, "vizwiz_copy": copy.name}


def small_config(tmp_path, name):
    """The repo's config, with settings this fake data needs (the index only reads data:)."""
    cfg = load_gan_config(f"configs/generate/{name}.yaml")
    if "vizwiz" in cfg["data"]:
        cfg["data"]["vizwiz"]["tune_frac"] = 0.4   # enough held-out photos for the realism probe
    if "es_split" in cfg["data"]:
        cfg["data"]["es_split"] = "hash"          # this fake data has no baselines index (tests/test_diffusion.py)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path), cfg


def test_condition_scales_the_es_val_grid_to_unit_range():
    g = S.grid()
    assert (len(g["iso"]), len(g["shutter_s"]), len(g["aperture"])) == (4, 4, 4)
    for iso in g["iso"]:
        for t in g["shutter_s"]:
            for n in g["aperture"]:
                v = S.encode(iso, t, n, "l1")
                assert v.shape == (S.META_DIM,) and np.all(np.abs(v) <= 1 + 1e-6)
    auto = S.condition({"mode": "auto_exposure", "light": "l5", "iso": None, "shutter_s": None, "aperture": None})
    assert auto.tolist() == [0, 0, 0, 0, -1, 1]
    manual = S.condition({"mode": "param_control", "light": "l1", "iso": g["iso"][0], "shutter_s": g["shutter_s"][0],
                          "aperture": g["aperture"][0]})
    assert manual[-1] == 0 and manual[4] == 1


def test_sample_camera():
    g = S.grid()
    cams = [S.sample_camera(random.Random(k), "mix", 0.25) for k in range(400)]
    auto = [c for c in cams if c["mode"] == "auto_exposure"]
    assert 50 < len(auto) < 150 and all(c["iso"] is None for c in auto)
    assert all(c["iso"] in g["iso"] and c["aperture"] in g["aperture"] for c in cams if c not in auto)
    assert S.sample_camera(random.Random("x"), "uniform") == S.sample_camera(random.Random("x"), "uniform")
    with pytest.raises(ValueError):
        S.sample_camera(random.Random(0), "nonsense")


def test_index_diff_es(gan_data, tmp_path):
    from generation.gan import index

    path, cfg = small_config(tmp_path, "diff_es")
    index.main(["--config", path, "--workers", "1"])
    out = gan_data["root"] / cfg["output_dir"] / "index"
    pairs = read_jsonl(out / "es_pairs.jsonl")
    assert len(pairs) == 19 * 3                                     # the photo es-test also has is left out
    assert "ILSVRC2012_val_100" not in {r["source_image"] for r in pairs}
    for r in pairs:
        assert r["ref_path"].startswith("imagenet_es/es-val/sampled_tin_no_resize/")  # relative to the data root
        expected = "train" if split_of(f"es:{r['source_image']}", 0.1, 0.0) == "train" else "tune"
        assert r["role"] == expected                                # the same split as es_val_train
        assert (r["iso"] is None) == (r["mode"] == "auto_exposure")
    tiny = read_jsonl(out / "tiny.jsonl")
    assert len(tiny) == 18 and sum(r["label"] is not None for r in tiny) == 12


def test_index_diff_vizwiz_removes_test_photos(gan_data, tmp_path):
    from generation.gan import index

    path, cfg = small_config(tmp_path, "diff_vizwiz")
    index.main(["--config", path, "--workers", "1"])
    out = gan_data["root"] / cfg["output_dir"] / "index"
    pool = {r["path"].rsplit("/", 1)[1] for r in read_jsonl(out / "vizwiz_pool.jsonl")}
    assert len(pool) == 31 - 5
    assert not pool & set(gan_data["vizwiz_test"]) and gan_data["vizwiz_copy"] not in pool
    reasons = {r["name"]: r["reason"] for r in read_jsonl(out / "vizwiz_excluded.jsonl")}
    assert reasons[gan_data["vizwiz_copy"]] == "looks like a test image"


def test_load_clean_crops_like_the_photo_then_passes_through_64(tmp_path):
    """A wide original: its centre square only, so it lines up with the centre-cropped camera photo; and the
    same 64x64 detour as a Tiny ImageNet image, so training and generation inputs match."""
    import torch

    from generation.gan.data import load_clean, load_rgb

    arr = np.zeros((100, 200, 3), np.uint8)
    arr[:, 35:165] = 255                      # white beyond the centre square, black side bands
    Image.fromarray(arr).save(tmp_path / "wide.png")
    x = load_clean(tmp_path / "wide.png", 128)
    assert x.shape == (3, 128, 128) and x.min() > 0.99   # no black band: cropped, not stretched
    tiny = tmp_path / "tiny.png"
    _img(tiny, 64, 7)
    up = torch.nn.functional.interpolate(load_rgb(tiny, 64)[None], size=(32, 32), mode="bilinear",
                                         align_corners=False)[0]
    assert torch.allclose(load_clean(tiny, 32), up)


def test_part_of_is_disjoint_balanced_and_fixed():
    from generation.gan.generate import part_of

    rows = [{"path": f"c{c}/img{k}.JPEG", "label": c} for c in range(3) for k in range(10)]
    parts = [part_of(rows, 3, k) for k in range(3)]
    for part in parts:
        assert sorted(r["label"] for r in part) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        assert part == [r for r in rows if r in part]                  # input order kept
    paths = [{r["path"] for r in part} for part in parts]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    assert part_of(list(reversed(rows)), 3, 1) == list(reversed(parts[1]))   # the order given doesn't matter
    assert len(part_of(rows, 3, 3)) == 3                               # only 1 left per class: what there is


def test_only_the_diffusion_versions_are_left(tmp_path):
    """The GANs are Genesis's: no GAN configs or GAN-made data sets in this repo, and generation.gan refuses
    the GAN modes."""
    from camawaremoe.utils.paths import REPO_ROOT

    names = {p.stem for p in (REPO_ROOT / "configs/generate").glob("*.yaml")}
    assert {"diff_es", "diff_vizwiz"} <= names and not {n for n in names if "gan" in n}
    assert not list((REPO_ROOT / "configs/data").glob("*gan*.yaml"))
    assert not list((REPO_ROOT / "configs/experiments").glob("*gan*.yaml"))
    cfg = yaml.safe_load(open(REPO_ROOT / "configs/generate/diff_es.yaml"))
    cfg["mode"] = "gan_es"
    (tmp_path / "gan_es.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="needs mode diff_es, diff_vizwiz"):
        load_gan_config(str(tmp_path / "gan_es.yaml"))
