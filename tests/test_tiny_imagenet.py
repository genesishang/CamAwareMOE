import pytest

from camawaremoe.classes import load_classes
from camawaremoe.data import tiny_imagenet


@pytest.fixture
def tin_root(tmp_path, monkeypatch):
    """A tiny Tiny ImageNet tree (the layout download_tiny_imagenet.sh makes) under a temporary data root."""
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    ours = load_classes()[0]["wordnet_id"]
    other = "n99999999"  # a Tiny ImageNet class that isn't ours
    root = tmp_path / "tiny_imagenet"
    files = [
        f"train/{ours}/images/{ours}_0.JPEG",
        f"train/{ours}/images/{ours}_1.JPEG",
        f"train/{other}/images/{other}_0.JPEG",
        "val/images/val_0.JPEG",
        "val/images/val_1.JPEG",
    ]
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(b"x")
    (root / f"train/{ours}/{ours}_boxes.txt").write_text("")  # not an image
    annotations = f"val_0.JPEG\t{other}\t0\t0\t63\t63\nval_1.JPEG\t{ours}\t1\t2\t60\t61\n"
    (root / "val/val_annotations.txt").write_text(annotations)
    return root, ours, other


def test_scan_reads_train_and_val_classes(tin_root):
    _, ours, other = tin_root
    rows = tiny_imagenet.scan()
    assert len(rows) == 5
    by_path = {r["path"]: r for r in rows}
    assert by_path[f"train/{ours}/images/{ours}_0.JPEG"] == {
        "path": f"train/{ours}/images/{ours}_0.JPEG", "split": "train", "wnid": ours, "label": 0,
        "class": load_classes()[0]["name"]}
    assert (by_path["val/images/val_0.JPEG"]["wnid"], by_path["val/images/val_0.JPEG"]["label"]) == (other, None)
    assert (by_path["val/images/val_1.JPEG"]["wnid"], by_path["val/images/val_1.JPEG"]["label"]) == (ours, 0)


def test_scan_can_keep_only_our_classes_and_one_split(tin_root):
    _, ours, _ = tin_root
    assert [r["path"] for r in tiny_imagenet.scan(ours_only=True, splits=("val",))] == ["val/images/val_1.JPEG"]
    assert {r["wnid"] for r in tiny_imagenet.scan(ours_only=True)} == {ours}


def test_val_image_missing_from_annotations_is_an_error(tin_root):
    root, _, _ = tin_root
    (root / "val/images/val_2.JPEG").write_bytes(b"x")
    with pytest.raises(ValueError, match="val_annotations"):
        tiny_imagenet.scan()
