import pytest

from generation.common import load_generation_config


@pytest.fixture
def gen_cfg(tmp_path, monkeypatch):
    """The default generation config, writing into a temporary folder, with a fake source pool
    (12 photos) in place of the prepared sources.jsonl."""
    import generation.manifest
    import generation.topup

    pool = [{"id": f"src{i}", "file": f"images/src{i}.jpg", "split": "train", "flaws": {"BLR": i % 3},
             "unrecognizable": 0} for i in range(12)]
    for module in (generation.manifest, generation.topup):
        monkeypatch.setattr(module, "load_sources", lambda cfg: pool)
    cfg = load_generation_config()
    cfg["output_dir"] = str(tmp_path / "synthetic")
    return cfg


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """A tiny data root with every dataset kind the trainer reads, as small real JPEGs:

    synthetic/fake_synth 3 classes x 40 kept images (+ 1 rejected), like a filtered generation run
    synthetic/fake_i2i   3 classes x 20 kept images from 12 source photos
    vizwiz/              6 VizWiz-Classification images across train/val/test, 1-2 labels each
    imagenet_es/         es-test: 4 shots, 3 of them in our classes, its originals folder and the
                         .complete marker the download writes; es-val: 40 source photos of 2 of our
                         classes x 3 shots, plus 1 photo es-test also has (to be dropped) and 1 photo
                         of a class that isn't ours
    """
    import json

    from PIL import Image

    from camawaremoe.classes import class_dir_name, load_classes

    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    classes = load_classes()[:3]

    def img(path, shade):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), (shade % 256, 80, 160)).save(path)

    for run, per_class in (("fake_synth", 40), ("fake_i2i", 20)):
        meta = []
        for ci, c in enumerate(classes):
            for k in range(per_class + (1 if run == "fake_synth" else 0)):
                rel = f"images/{class_dir_name(c)}/{c['imagenet_idx']:03d}_{k:04d}.jpg"
                img(tmp_path / "synthetic" / run / rel, ci * 60 + k)
                row = {"id": f"{c['imagenet_idx']:03d}_{k:04d}", "imagenet_idx": c["imagenet_idx"], "class": c["name"],
                       "file": rel, "kept": k < per_class}
                if run == "fake_i2i":
                    row.update(source_id=f"VizWiz_train_{(ci * per_class + k) % 12:08d}", strength=0.65,
                               source_flaws={"BLR": k % 5})
                meta.append(row)
        (tmp_path / "synthetic" / run / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in meta))

    gt = {}
    for i, split in enumerate(["train", "train", "val", "val", "test", "test"]):
        name = f"VizWiz_{split}_{i:08d}.jpg"
        img(tmp_path / "vizwiz/images" / split / name, i * 30)
        labels = [classes[i % 3]["imagenet_idx"]] + ([classes[(i + 1) % 3]["imagenet_idx"]] if i % 2 else [])
        gt[name] = {"labels": labels, "flaws": {"BLR": i % 2 == 0, "DRK": i == 3, "NON": i % 2 == 1}}
    (tmp_path / "vizwiz/classification").mkdir(parents=True)
    (tmp_path / "vizwiz/classification/ground_truth.json").write_text(json.dumps(gt))

    ours = classes[0]["wordnet_id"]
    for rel in [f"es-test/param_control/l1/param_1/{ours}/ILSVRC2012_val_1.JPEG",
                f"es-test/param_control/l5/param_27/{ours}/ILSVRC2012_val_1.JPEG",
                f"es-test/auto_exposure/l1/param_2/{ours}/ILSVRC2012_val_1.JPEG",
                "es-test/param_control/l1/param_1/n99999999/ILSVRC2012_val_2.JPEG"]:
        img(tmp_path / "imagenet_es" / rel, 50)
    img(tmp_path / "imagenet_es/es-test/sampled_tin_no_resize2" / ours / "ILSVRC2012_val_1.JPEG", 50)
    (tmp_path / "imagenet_es/es-test/.complete").touch()
    val_photos = [(classes[k % 2]["wordnet_id"], f"ILSVRC2012_val_{100 + k}") for k in range(40)]
    val_photos += [(ours, "ILSVRC2012_val_1"), ("n99999999", "ILSVRC2012_val_3")]
    for wnid, name in val_photos:
        for shot in ("param_control/l1/param_1", "param_control/l5/param_64", "auto_exposure/l1/param_2"):
            img(tmp_path / "imagenet_es/es-val" / shot / wnid / f"{name}.JPEG", 90)
    return {"root": tmp_path, "classes": classes}
