"""generation.gan on tiny fake data: settings encoding, the index (with its test-photo exclusions), and
both generators end to end (index -> train a few steps -> generate -> read back as a dataset)."""

import json
import random

import numpy as np
import pytest
import yaml
from PIL import Image

from camawaremoe.classes import load_classes
from camawaremoe.data.datasets import get_dataset, split_of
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


def small_config(tmp_path, name, **train):
    """The repo's GAN config shrunk for a CPU test. Generation uses classes: ours (our 55 classes, labelled with
    ours), which this fake data supports without a baselines index; the configs' own Genesis-way sets (classes:
    tiny, parts) are tested in tests/test_diffusion.py."""
    cfg = load_gan_config(f"configs/generate/{name}.yaml")
    cfg["train"].update(res=32, batch_size=2, num_workers=0, sample_every=1, **train)
    cfg.pop("sets", None)
    for key in ("per_class", "part", "source"):
        cfg["generate"].pop(key, None)
    cfg["generate"].update(classes="ours", batch_size=4)
    if cfg["mode"] == "gan_es":
        cfg["generate"].update(settings="mix", variants=2)
    cfg["realism"].update(n=8, res=32, epochs=1)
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


def test_index_gan_es(gan_data, tmp_path):
    from generation.gan import index

    path, cfg = small_config(tmp_path, "gan_es_v2")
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


def test_index_cyclegan_removes_test_photos(gan_data, tmp_path):
    from generation.gan import index

    path, cfg = small_config(tmp_path, "cyclegan_vizwiz")
    index.main(["--config", path, "--workers", "1"])
    out = gan_data["root"] / cfg["output_dir"] / "index"
    pool = {r["path"].rsplit("/", 1)[1] for r in read_jsonl(out / "vizwiz_pool.jsonl")}
    assert len(pool) == 31 - 5
    assert not pool & set(gan_data["vizwiz_test"]) and gan_data["vizwiz_copy"] not in pool
    reasons = {r["name"]: r["reason"] for r in read_jsonl(out / "vizwiz_excluded.jsonl")}
    assert reasons[gan_data["vizwiz_copy"]] == "looks like a test image"


def _read_back(run):
    cfg = {"name": "t", "kind": "synthetic", "runs": [run], "val_frac": 0.05, "test_frac": 0.05}
    return [it for split in ("train", "val", "test") for it in get_dataset(cfg, split, None).items]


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


def test_gan_es_end_to_end(gan_data, tmp_path):
    from generation.gan import check_pairs, evaluate, extra_checks, generate, index, plot_settings, realism, train

    path, cfg = small_config(tmp_path, "gan_es_v2", snapshot_every=1)
    index.main(["--config", path, "--workers", "1"])
    check_pairs.main(["--config", path, "--res", "32", "--n", "2"])
    train.main(["--config", path, "--max-steps", "2", "--device", "cpu"])
    run = gan_data["root"] / cfg["output_dir"]
    assert (run / "model/last.pt").exists() and (run / "model/sample_000001.png").exists()
    with pytest.raises(SystemExit):                                  # never overwrites a model silently
        train.main(["--config", path, "--max-steps", "1", "--device", "cpu"])
    assert (run / "model/G_epoch01.pt").exists()                    # snapshot_every: 1
    evaluate.main(["--config", path, "--workers", "0", "--device", "cpu"])
    assert (run / "model/eval_per_setting.csv").exists()
    extra_checks.main(["--config", path, "--n", "6", "--workers", "0", "--device", "cpu"])
    checks = json.loads((run / "model/extra_checks.json").read_text())
    assert checks["checkpoint"] == "last.pt" and checks["tune_over_train_l1"] > 0
    assert set(checks["per_setting"]) == {"brightness", "noise", "sharpness"}
    for step in (evaluate, extra_checks):                           # the same for a snapshot, under its own name
        step.main(["--config", path, "--checkpoint", "G_epoch01.pt", "--workers", "0", "--device", "cpu"])
    assert (run / "model/eval_per_setting_G_epoch01.csv").exists()
    plot_settings.main(["--config", path])
    plot_settings.main(["--config", path, "--checkpoint", "G_epoch01.pt"])
    assert (run / "model/settings_scatter.png").exists() and (run / "model/settings_scatter_G_epoch01.png").exists()
    assert json.loads((run / "model/extra_checks_G_epoch01.json").read_text())["checkpoint"] == "G_epoch01.pt"
    with pytest.raises(SystemExit, match="No checkpoint"):
        evaluate.main(["--config", path, "--checkpoint", "G_epoch99.pt", "--device", "cpu"])

    generate.main(["--config", path, "--device", "cpu"])
    rows = read_jsonl(run / "metadata.jsonl")
    assert len(rows) == 12 * cfg["generate"]["variants"]           # our classes only
    assert all((run / r["file"]).exists() and r["camera"]["light"] in S.LIGHTS for r in rows)
    items = _read_back(cfg["output_dir"])
    assert len(items) == len(rows)
    assert {it.labels[0] for it in items} == {0, 1}
    manual = [it for it in items if it.meta["mode"] == "param_control"]
    assert manual and all(it.meta["iso"] in S.grid()["iso"] and it.meta["shutter"] for it in manual)

    # A repeat is a no-op with the same cameras; a changed generation setting is refused.
    generate.main(["--config", path, "--device", "cpu"])
    assert read_jsonl(run / "metadata.jsonl") == rows
    changed = yaml.safe_load(open(path))
    changed["generate"]["p_auto"] = 0.9
    (tmp_path / "changed.yaml").write_text(yaml.safe_dump(changed))
    with pytest.raises(SystemExit):
        generate.main(["--config", str(tmp_path / "changed.yaml"), "--device", "cpu"])

    realism.main(["--config", path, "--workers", "0", "--device", "cpu"])
    assert json.loads((run / "model/realism.json").read_text())["history"]

    # Images from a snapshot instead: a different checkpoint, so only with --force.
    with pytest.raises(SystemExit, match="different settings"):
        generate.main(["--config", path, "--checkpoint", "G_epoch01.pt", "--device", "cpu"])
    generate.main(["--config", path, "--checkpoint", "G_epoch01.pt", "--device", "cpu", "--force"])
    used = json.loads((run / "generation_config.json").read_text())
    assert used["checkpoint"].endswith("G_epoch01.pt")

    # Retraining clears the old snapshots and check results, so they can't pass for the new training's (the
    # pipeline skips a check whose result file exists); the data check (check_pairs.png) stays.
    (run / "model/G_epoch07.pt").write_bytes(b"old")
    assert (run / "model/extra_checks_G_epoch01.json").exists() and (run / "model/realism.json").exists()
    train.main(["--config", path, "--max-steps", "1", "--device", "cpu", "--force"])
    assert sorted(p.name for p in (run / "model").glob("G_epoch*.pt")) == ["G_epoch01.pt"]
    left = {p.name for p in (run / "model").iterdir()}
    assert not {n for n in left if n.startswith(("eval_per_setting", "extra_checks", "settings_scatter", "realism"))}
    assert "check_pairs.png" in left


def test_cyclegan_end_to_end(gan_data, tmp_path):
    from generation.gan import generate, index, plot_settings, realism, train

    path, cfg = small_config(tmp_path, "cyclegan_vizwiz", save_every=1)
    index.main(["--config", path, "--workers", "1"])
    train.main(["--config", path, "--max-steps", "2", "--device", "cpu"])
    run = gan_data["root"] / cfg["output_dir"]

    # A checkpoint without train_done.json is from a stopped training: generate won't use it, and train
    # only starts over with --force (which writes the marker again).
    (run / "model/train_done.json").unlink()
    with pytest.raises(SystemExit, match="stopped before it finished"):
        generate.main(["--config", path, "--device", "cpu"])
    with pytest.raises(SystemExit, match="stopped before it finished"):
        train.main(["--config", path, "--max-steps", "1", "--device", "cpu"])
    train.main(["--config", path, "--max-steps", "2", "--device", "cpu", "--force"])
    assert (run / "model/train_done.json").exists()

    generate.main(["--config", path, "--device", "cpu"])
    rows = read_jsonl(run / "metadata.jsonl")
    assert len(rows) == 12 and all("camera" not in r for r in rows)
    items = _read_back(cfg["output_dir"])
    assert len(items) == 12 and all("iso" not in it.meta for it in items)
    realism.main(["--config", path, "--workers", "0", "--device", "cpu"])
    with pytest.raises(SystemExit, match="no camera settings"):
        plot_settings.main(["--config", path])

    # Class-balanced parts: each in a folder of its own, from the same model, never sharing a source image.
    parts = []
    for k in (0, 1):
        generate.main(["--config", path, "--device", "cpu", "--per-class", "3", "--part", str(k)])
        run_folder = gan_data["root"] / cfg["output_dir"]
        folder = run_folder / f"{run_folder.name}_pc3_p{k}"                # inside the model's folder
        part_rows = read_jsonl(folder / "metadata.jsonl")
        assert len(part_rows) == 6 and all((folder / r["file"]).exists() for r in part_rows)
        assert sorted(r["class"] for r in part_rows).count(part_rows[0]["class"]) == 3   # 3 per class
        parts.append({r["source_id"] for r in part_rows})
    assert not parts[0] & parts[1]
    assert read_jsonl(run / "metadata.jsonl") == rows                 # the full set is untouched
    realism.main(["--config", path, "--workers", "0", "--device", "cpu", "--per-class", "3", "--part", "1"])
    assert (run_folder / f"{run_folder.name}_pc3_p1" / "realism.json").exists()
    with pytest.raises(SystemExit, match="needs --per-class"):
        generate.main(["--config", path, "--device", "cpu", "--part", "1"])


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


def test_gan_configs_load():
    from camawaremoe.utils.paths import REPO_ROOT

    gan1 = load_gan_config("configs/generate/gan_es_v2.yaml")
    gan2 = load_gan_config("configs/generate/cyclegan_vizwiz.yaml")
    assert gan1["train"]["snapshot_every"] == 4 and gan2["train"]["identity_weight"] == 5.0
    # Genesis's way, like the diffusion versions: all 200 Tiny classes, 150 per class, his parts 0 / 1 / 2.
    for cfg, part, source in ((gan1, 0, "gan_es"), (gan2, 2, "gan_vizwiz")):
        g = cfg["generate"]
        assert (g["classes"], g["per_class"], g["part"], g["variants"], g["source"]) == ("tiny", 150, part, 1, source)
    assert gan1["sets"] == [{"part": 0, "settings": "grid"}, {"part": 1, "settings": "auto"}]
    used = {p.name for p in (REPO_ROOT / "configs/generate").glob("*.yaml")}
    assert {"gan_es.yaml", "cyclegan_vizwiz_v2.yaml"}.isdisjoint(used)   # the versions we don't use were removed
    # The old 55-class GAN sets and the MoE configs that read them are gone (EXPERIMENT_CHOICES.md 3.14).
    assert not list((REPO_ROOT / "configs/data").glob("*gan*.yaml"))
    assert not list((REPO_ROOT / "configs/experiments").glob("*gan*.yaml"))
