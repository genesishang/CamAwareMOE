import math

import pytest

from camawaremoe.classes import load_classes, wordnet_index
from camawaremoe.data import imagenet_es


@pytest.fixture
def es_root(tmp_path, monkeypatch):
    """A tiny ImageNet-ES tree (the layout download_imagenet_es.sh makes) under a temporary data root."""
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    ours = load_classes()[0]["wordnet_id"]
    other = "n99999999"  # a Tiny ImageNet class that isn't ours
    root = tmp_path / "imagenet_es"
    files = [
        f"es-val/param_control/l1/param_20/{ours}/ILSVRC2012_val_00000001.JPEG",
        f"es-val/auto_exposure/l5/param_3/{other}/ILSVRC2012_val_00000002.JPEG",
        f"es-val/sampled_tin_no_resize/{ours}/ILSVRC2012_val_00000001.JPEG",
        f"es-test/param_control/l5/param_7/{ours}/ILSVRC2012_val_00000003.JPEG",
        f"es-test/sampled_tin_no_resize2/{other}/ILSVRC2012_val_00000004.JPEG",
        f"es-test/sampled_tin_no_resize2/{other}/ILSVRC2012_val_00000004.json",  # stray metadata in the zip
    ]
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(b"x")
    return ours, other


def test_parse_reads_mode_light_param_and_class():
    r = imagenet_es.parse("es-val/param_control/l1/param_20/n02843684/ILSVRC2012_val_00026344.JPEG")
    log2_exposure = r.pop("log2_exposure")
    assert r == {"path": "es-val/param_control/l1/param_20/n02843684/ILSVRC2012_val_00026344.JPEG",
                 "split": "es-val", "mode": "param_control", "light": "l1", "param": 20,
                 "wnid": "n02843684", "source_image": "ILSVRC2012_val_00026344",
                 "iso": 12800, "shutter_s": 0.4, "aperture": 8.0}
    assert log2_exposure == pytest.approx(math.log2(0.4 * 12800 / 8.0 ** 2))
    ref = imagenet_es.parse("es-test/sampled_tin_no_resize2/n02843684/ILSVRC2012_val_00026344.JPEG")
    assert (ref["mode"], ref["light"], ref["param"], ref["iso"]) == ("reference", None, None, None)
    auto = imagenet_es.parse("es-val/auto_exposure/l5/param_3/n02843684/x.JPEG")
    assert (auto["param"], auto["iso"], auto["log2_exposure"]) == (3, None, None)  # the camera chose
    assert imagenet_es.parse("es-test/sampled_tin_no_resize2/n02843684/x.json") is None
    assert imagenet_es.parse("es-train/tin_no_resize_sample_removed/n02843684/x.JPEG") is None


def test_scan_labels_only_our_classes(es_root):
    ours, other = es_root
    rows = imagenet_es.scan()
    assert len(rows) == 5  # the .json is skipped
    for r in rows:
        assert r["label"] == (wordnet_index()[ours] if r["wnid"] == ours else None)
    assert {r["wnid"] for r in imagenet_es.scan(ours_only=True)} == {ours}
    assert {r["split"] for r in imagenet_es.scan(splits=("es-test",))} == {"es-test"}


def test_main_prints_a_summary(es_root, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["imagenet_es"])
    imagenet_es.main()
    out = capsys.readouterr().out
    assert "5 images, 2 classes; 3 images in 1 of our classes" in out


# Rows copied by hand from the ImageNet-ES repo's settings/*.csv (idx, iso, ss, aperture).
@pytest.mark.parametrize("split, k, iso, shutter_s, aperture", [
    ("es-val", 1, 200, 0.4, 5.0),          # 0,1.0,200,"0""4",f5.0
    ("es-val", 20, 12800, 0.4, 8.0),       # 0,20.0,12800,"0""4",f8.0
    ("es-val", 43, 3200, 1 / 160, 13.0),   # 0,43.0,3200,1/160,f13
    ("es-val", 64, 12800, 1 / 1250, 20.0), # 0,64.0,12800,1/1250,f20
    ("es-test", 1, 250, 1 / 4, 5.0),       # 0,1.0,250,1/4,f5.0
    ("es-test", 7, 250, 1 / 1000, 5.0),    # 0,7.0,250,1/1000,f5.0
    ("es-test", 27, 16000, 1 / 1000, 16.0),  # 0,27.0,16000,1/1000,f16
])
def test_camera_settings_match_the_repo_tables(split, k, iso, shutter_s, aperture):
    s = imagenet_es.camera_settings(split)[k]
    assert (s["iso"], s["aperture"]) == (iso, aperture)
    assert s["shutter_s"] == pytest.approx(shutter_s)


def test_camera_grids_are_complete_and_disjoint():
    val, test = imagenet_es.camera_settings("es-val"), imagenet_es.camera_settings("es-test")
    assert sorted(val) == list(range(1, 65)) and sorted(test) == list(range(1, 28))
    def key(s):
        return s["iso"], round(s["shutter_s"], 6), s["aperture"]

    assert len({key(s) for s in val.values()}) == 64
    assert not {key(s) for s in val.values()} & {key(s) for s in test.values()}  # es-test settings are unseen


def test_unknown_param_is_an_error():
    with pytest.raises(ValueError, match="param_99"):
        imagenet_es.parse("es-test/param_control/l1/param_99/n02843684/x.JPEG")


def test_settings_live_next_to_the_images_or_fall_back_to_the_repo_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    assert imagenet_es.settings_dir() == imagenet_es.REPO_SETTINGS   # none in this data root: the copy in git
    assert imagenet_es.REPO_SETTINGS == imagenet_es.REPO_ROOT / "data/imagenet_es/settings"
    here = tmp_path / "imagenet_es/settings"
    here.mkdir(parents=True)
    for name in imagenet_es.SETTINGS_FILES.values():
        (here / name).write_text((imagenet_es.REPO_SETTINGS / name).read_text())
    assert imagenet_es.settings_dir() == here   # next to the downloaded images wins


def test_missing_settings_tables_explain_how_to_restore_them(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(imagenet_es, "REPO_SETTINGS", tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="restore data/imagenet_es/settings"):
        imagenet_es.camera_settings("es-val")

