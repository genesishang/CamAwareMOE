import json
import sys
from collections import Counter

import numpy as np
import pytest
import yaml
from PIL import Image

from camawaremoe.generation import sources
from camawaremoe.generation.common import load_generation_config, sources_dir
from camawaremoe.generation.manifest import build_manifest
from camawaremoe.utils.io import read_jsonl


def _photo(seed, size=(120, 90)):
    """A smooth random image (upsampled noise), so its dHash survives resizing and JPEG."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


@pytest.fixture
def vizwiz(tmp_path, monkeypatch):
    """A tiny fake VizWiz under a temporary data root (the layout download_vizwiz.sh makes), and an
    img2img config pointing at it.

    6 train + 2 val annotated photos; train_5 is all black. VizWiz-Classification lists train_0
    by name, plus two test images: a resized, recompressed copy of train_1 (must be excluded as a
    look-alike) and an all-black photo (near-blank: must NOT knock out the black train_5).
    """
    root = tmp_path / "data"
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(root))
    v = root / "vizwiz"
    names = {"train": [f"VizWiz_train_{i:08d}.jpg" for i in range(6)],
             "val": [f"VizWiz_val_{i:08d}.jpg" for i in range(2)]}
    (v / "quality_issues").mkdir(parents=True)
    for split, files in names.items():
        (v / "images" / split).mkdir(parents=True)
        ann = []
        for i, name in enumerate(files):
            _photo(len(ann) + (100 if split == "val" else 0)).save(v / "images" / split / name, quality=95)
            ann.append({"image": name, "flaws": {"BLR": i % 5, "DRK": 0, "NON": 0}, "unrecognizable": 0})
        (v / f"quality_issues/{split}.json").write_text(json.dumps(ann))
    Image.new("RGB", (120, 90)).save(v / "images/train" / names["train"][5])
    (v / "images/test").mkdir()
    Image.open(v / "images/train" / names["train"][1]).resize((300, 225)).save(
        v / "images/test/VizWiz_test_00000000.jpg", quality=70)
    Image.new("RGB", (100, 100), (2, 2, 2)).save(v / "images/test/VizWiz_test_00000001.jpg")
    (v / "classification").mkdir()
    (v / "classification/annotations.json").write_text(json.dumps({
        "categories": [], "images": [names["train"][0], "VizWiz_test_00000000.jpg", "VizWiz_test_00000001.jpg"]}))

    cfg = load_generation_config("configs/generate/schnell_i2i.yaml")
    cfg.update(width=64, height=64, output_dir="synthetic/i2i_test")
    cfg["pilot"] = {"classes": ["water bottle", "pot", "lion"], "per_class": 5}
    path = tmp_path / "i2i.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return cfg, str(path), names


def run_sources(monkeypatch, config, *flags):
    monkeypatch.setattr(sys, "argv", ["sources", "--config", config, "--workers", "1", *flags])
    sources.main()


def test_parse_annotations_checks_format():
    rows = sources.parse_annotations([{"image": "a.jpg", "flaws": {"BLR": 2}, "unrecognizable": 1}], "train")
    assert rows == [{"name": "a.jpg", "split": "train", "flaws": {"BLR": 2}, "unrecognizable": 1}]
    with pytest.raises(ValueError, match="unknown flaw"):
        sources.parse_annotations([{"image": "a.jpg", "flaws": {"BLURRY": 2}}], "train")
    with pytest.raises(ValueError):
        sources.parse_annotations({"annotations": []}, "train")


def test_nearest_counts_differing_bits():
    ref = np.array([[0] * 64, [1] * 64], dtype=bool)
    q = np.array([[1] * 3 + [0] * 61, [1] * 60 + [0] * 4], dtype=bool)
    idx, dist = sources.nearest(q, ref)
    assert idx.tolist() == [0, 1] and dist.tolist() == [3, 4]


def test_test_image_names():
    assert sources.test_image_names({"images": ["VizWiz_val_1.jpg", {"file_name": "VizWiz_test_2.jpg"}]}) == {
        "VizWiz_val_1.jpg", "VizWiz_test_2.jpg"}
    with pytest.raises(ValueError):
        sources.test_image_names([])


def test_hash_roundtrip():
    bits = sources.dhash_bits(_photo(1))
    assert (sources.hex_to_bits(sources.bits_to_hex(bits)) == bits).all()


def test_sources_exclude_test_images_and_crop(vizwiz, monkeypatch):
    cfg, config, names = vizwiz
    run_sources(monkeypatch, config)
    out = sources_dir(cfg)
    rows = read_jsonl(out / "sources.jsonl")
    kept = {r["id"] + ".jpg" for r in rows}
    assert kept == set(names["train"][2:] + names["val"])
    reasons = {e["name"]: e["reason"] for e in read_jsonl(out / "excluded.jsonl")}
    assert reasons[names["train"][0]] == "VizWiz-Classification test image"
    assert reasons[names["train"][1]] == "looks like a test image"
    for r in rows:
        assert Image.open(out / r["file"]).size == (64, 64)
    assert next(r for r in rows if r["id"] == "VizWiz_train_00000003")["flaws"]["BLR"] == 3


def test_sources_rerun_is_noop_and_changed_settings_refused(vizwiz, monkeypatch, capsys):
    cfg, config, _ = vizwiz
    run_sources(monkeypatch, config)
    run_sources(monkeypatch, config)
    assert "already prepared" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="different settings"):
        run_sources(monkeypatch, config, "--no-exclusion")


def test_sources_refuse_without_test_set(vizwiz, monkeypatch, tmp_path):
    cfg, config, _ = vizwiz
    cfg["sources"]["exclude_list"] = "vizwiz/missing.json"
    (tmp_path / "i2i.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="not found"):
        run_sources(monkeypatch, config)


def test_img2img_manifest(vizwiz, monkeypatch):
    cfg, config, _ = vizwiz
    run_sources(monkeypatch, config)
    rows = build_manifest(cfg, pilot=True)
    assert rows == build_manifest(cfg, pilot=True)
    pool = read_jsonl(sources_dir(cfg) / "sources.jsonl")
    uses = Counter(r["source_id"] for r in rows)
    # 15 rows over 6 sources: dealt in rounds, so each is used 2 or 3 times.
    assert set(uses) == {s["id"] for s in pool} and set(uses.values()) <= {2, 3}
    assert {r["strength"] for r in rows} <= set(cfg["strengths"])
    by_id = {s["id"]: s for s in pool}
    for r in rows:
        assert r["source_flaws"] == by_id[r["source_id"]]["flaws"]
        assert r["mode"] == "img2img" and "phone" not in r["prompt"].lower()


def test_manifest_without_sources_explains(vizwiz):
    cfg, _, _ = vizwiz
    with pytest.raises(SystemExit, match="Run: python -m camawaremoe.generation.sources"):
        build_manifest(cfg, pilot=True)


def test_text2img_config_has_no_sources_step(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sources", "--config", "configs/generate/schnell_v2.yaml"])
    sources.main()
    assert "Not an img2img config" in capsys.readouterr().out
    assert "source_id" not in build_manifest(load_generation_config("configs/generate/schnell_v2.yaml"), True)[0]
