"""The Tiny ImageNet baselines (baselines/) on a tiny fake data root, on the CPU, with random weights."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from baselines.classes import IMAGENET_1K_WNIDS, TINY_IN_1K, TINY_WNIDS
from camawaremoe.classes import load_classes

# Three classes Tiny ImageNet and our VizWiz classes share (so a synthetic run can be mapped).
SHARED = [c for c in load_classes() if c["wordnet_id"] in TINY_WNIDS][:3]
WNIDS = [c["wordnet_id"] for c in SHARED]
LABEL = {w: TINY_WNIDS.index(w) for w in WNIDS}


def img(path, shade, size=32):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(shade)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


@pytest.fixture
def base_root(tmp_path, monkeypatch):
    """Tiny ImageNet: 3 classes x 20 train images. ImageNet-ES: es-val 5 scenes per class, each shot at 2
    manual settings (l1, l5) and auto exposure, plus 1 scene es-test also has; es-test: 1 scene per class.
    VizWiz-Classification: 4 photos, 3 with a Tiny class (one with two), 1 without."""
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    for ci, w in enumerate(WNIDS):
        for k in range(20):
            img(tmp_path / f"tiny_imagenet/train/{w}/images/{w}_{k}.JPEG", ci * 100 + k)
    es = tmp_path / "imagenet_es"
    shots = ("param_control/l1/param_1", "param_control/l5/param_64", "auto_exposure/l1/param_2")
    for ci, w in enumerate(WNIDS):
        scenes = [f"ILSVRC2012_val_{ci}{k:02d}.JPEG" for k in range(5)]
        if ci == 0:
            scenes.append("ILSVRC2012_val_999.JPEG")  # es-test has it too
        for s in scenes:
            img(es / "es-val/sampled_tin_no_resize" / w / s, 7)
            for shot in shots:
                img(es / "es-val" / shot / w / s, 8)
        t = "ILSVRC2012_val_999.JPEG" if ci == 0 else f"ILSVRC2012_val_9{ci}0.JPEG"
        img(es / "es-test/sampled_tin_no_resize2" / w / t, 9)
        for shot in ("param_control/l1/param_1", "param_control/l5/param_27", "auto_exposure/l1/param_2"):
            img(es / "es-test" / shot / w / t, 10)
    (es / "es-test/.complete").touch()
    gt = {}
    for i, split in enumerate(["train", "val", "test", "test"]):
        name = f"VizWiz_{split}_{i:08d}.jpg"
        img(tmp_path / "vizwiz/images" / split / name, 200 + i)
        labels = [TINY_IN_1K[LABEL[WNIDS[i % 3]]]] if i < 3 else [0]  # class 0 (tench) isn't in Tiny
        if i == 1:
            labels.append(TINY_IN_1K[LABEL[WNIDS[2]]])
        gt[name] = {"labels": labels, "flaws": {"BLR": i == 0, "NON": i != 0}} if i != 2 else {"labels": labels}
    (tmp_path / "vizwiz/classification").mkdir(parents=True)
    (tmp_path / "vizwiz/classification/ground_truth.json").write_text(json.dumps(gt))
    return tmp_path


@pytest.fixture
def root(base_root):
    from baselines import index

    index.main([])
    return base_root


def test_class_lists():
    assert len(TINY_WNIDS) == 200 and TINY_WNIDS == sorted(TINY_WNIDS)
    assert len(IMAGENET_1K_WNIDS) == 1000 and [IMAGENET_1K_WNIDS[i] for i in TINY_IN_1K] == TINY_WNIDS


def test_index_splits(root):
    out = root / "baselines/index"
    assert (out / "classes.txt").read_text().split() == TINY_WNIDS
    es = pd.read_csv(out / "imagenet_es.csv")
    val = es[es.split == "es-val"]
    # Split by scene, 1 tune scene per class; the scene es-test also has is gone from es-val.
    assert set(val.groupby("wnid").apply(lambda g: g[g.role == "tune"].scene_id.nunique())) == {1}
    assert not set(val[val.role == "train"].scene_id) & set(val[val.role == "tune"].scene_id)
    assert "ILSVRC2012_val_999.JPEG" not in set(val.scene_id)
    assert set(es[es.split == "es-test"].role) == {"test"}
    assert len(es) == 3 * 5 * 3 + 3 * 3
    # Camera values for manual photos only (es-val param_64 = ISO 12800, 1/1250 s, f/20).
    manual = val[(val.capture == "manual") & (val.param_k == 64)].iloc[0]
    assert (manual.iso, manual.aperture, round(1 / manual.shutter)) == (12800, 20, 1250)
    assert val[val.capture == "auto"].iso.isna().all()
    assert not es.path.str.startswith("/").any() and (es.ref_path.str.len() > 0).all()

    tiny = pd.read_csv(out / "tiny_imagenet.csv")
    assert tiny.groupby("wnid").role.apply(lambda r: (r == "tune").sum()).tolist() == [2, 2, 2]
    assert (tiny.label == tiny.wnid.map(LABEL)).all()

    vz = pd.read_csv(out / "vizwiz_test.csv")
    vz = vz.set_index("name")
    assert len(vz) == 3 and vz.labels["VizWiz_val_00000001.jpg"] == ";".join(
        map(str, sorted([LABEL[WNIDS[1]], LABEL[WNIDS[2]]])))
    assert vz["flags"].to_dict() == {"VizWiz_train_00000000.jpg": "BLR", "VizWiz_val_00000001.jpg": "none",
                                  "VizWiz_test_00000002.jpg": "unknown"}


def test_index_is_repeatable(root):
    from baselines import index

    out = root / "baselines/index"
    first = (out / "imagenet_es.csv").read_text(), (out / "tiny_imagenet.csv").read_text()
    index.main([])
    assert ((out / "imagenet_es.csv").read_text(), (out / "tiny_imagenet.csv").read_text()) == first


def test_index_refuses_without_es_test(base_root):
    from baselines import index

    (base_root / "imagenet_es/es-test/.complete").unlink()
    with pytest.raises(SystemExit, match="es-test"):
        index.main([])


def test_augmentation_is_repeatable(root):
    from baselines.augment import FLAWS, apply_flaw, random_camera
    from baselines.data import TinyAugmented, tiny_from_index

    items, _ = tiny_from_index()
    for mode in ("flaws", "camera", "mixed", "geometric"):
        a = TinyAugmented(items[:6], mode, fixed=True, seed=3)
        b = TinyAugmented(items[:6], mode, fixed=True, seed=3)
        for i in range(6):
            (x, _, ia), (y, _, ib) = a[i], b[i]
            assert np.array_equal(np.asarray(x), np.asarray(y)) and ia == ib
    photo = Image.open(items[0][0]).convert("RGB")
    for f in FLAWS:
        out = [np.asarray(apply_flaw(photo, f, np.random.default_rng(1), 0.5)) for _ in range(2)]
        assert np.array_equal(*out) and out[0].shape == (32, 32, 3)
    _, s = random_camera(photo, np.random.default_rng(0), grid=True)
    assert s["iso"] in (200, 800, 3200, 12800) and s["light"] in ("l1", "l5")


def fake_gan_run(root):
    """A GAN-style synthetic run: 4 images per class, one made from a held-out Tiny image."""
    from baselines.data import read_index

    held = read_index("tiny_imagenet").query("role == 'tune'").path.iloc[0]
    run = root / "synthetic/fake_gan"
    rows = []
    for c in SHARED:
        for k in range(4):
            rel = f"images/{c['imagenet_idx']}/{c['wordnet_id']}_{k}_v0.jpg"
            img(run / rel, 300 + k)
            source = f"tiny:elsewhere_{c['wordnet_id']}_{k}"
            rows.append({"id": f"{c['wordnet_id']}_{k}_v0", "imagenet_idx": c["imagenet_idx"], "class": c["name"],
                         "file": rel, "kept": True, "source_id": source})
    rows[0]["source_id"] = "tiny:" + held.rsplit("/", 1)[1].rsplit(".", 1)[0]
    (run / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


def test_extra_from_a_synthetic_run(root):
    from baselines.data import load_extra

    fake_gan_run(root)
    [(src, items)] = load_extra(["synthetic/fake_gan"])
    assert len(items) == 11  # 12 minus the one made from a held-out Tiny image
    assert {lab for _, lab in items} == set(LABEL.values()) and all(p.exists() for p, _ in items)
    [(_, two_per_class)] = load_extra(["synthetic/fake_gan"], n_total=6)
    assert sorted(lab for _, lab in two_per_class) == sorted(2 * list(LABEL.values()))


def test_train_test_and_collect(root):
    from baselines import collect, test, train

    fake_gan_run(root)
    common = ["--epochs", "1", "--batch-size", "4", "--img-size", "32", "--workers", "0", "--device", "cpu",
              "--no-pretrained", "--es-limit", "12"]
    train.main(["--mode", "mixed", "--seed", "0", *common])
    train.main(["--mode", "clean", "--seed", "0", "--extra", "synthetic/fake_gan", "--extra-n", "6", *common])
    runs = root / "runs/baselines"
    plain, extra = runs / "mobilenet_v3_tiny+es_mixed_s0", runs / "mobilenet_v3_tiny+es_clean_s0_extra6_fake_gan"
    for run in (plain, extra):
        assert {"model.pt", "best.pt", "history.json", "summary.json", "config.json"} <= {p.name for p in run.iterdir()}
    assert json.loads((extra / "config.json").read_text())["extra_used"] == {"synthetic/fake_gan": 6}

    for ckpt in (plain / "best.pt", extra / "best.pt"):
        test.main(["--checkpoint", str(ckpt), "--tests", "es_test_auto,vizwiz", "--img-size", "32",
                   "--workers", "0", "--device", "cpu"])
    test.main(["--checkpoint", str(plain / "best.pt"), "--tests", "es_test_manual,es_tune", "--tag", "manual",
               "--img-size", "32", "--workers", "0", "--device", "cpu"])
    summary = json.loads((plain / "test_summary.json").read_text())
    assert summary["es_test_auto"]["n_images"] == 3
    assert summary["vizwiz"]["n_images"] == 3 and summary["vizwiz"]["n_classes"] == 3
    assert set(summary["vizwiz"]["by_flag"]) == {"BLR", "none", "unknown"}
    preds = pd.read_csv(plain / "test_predictions.csv")
    vz = preds[preds.test == "vizwiz"]
    assert set(vz.prediction) <= set(LABEL.values())  # only the classes VizWiz can score
    manual = json.loads((plain / "test_summary_manual.json").read_text())
    assert manual["es_test_manual"]["n_images"] == 6 and set(manual["es_tune"]["by_capture"]) == {"auto", "manual"}

    collect.main([])
    table = pd.read_csv(runs / "baseline_results.csv")
    assert table[["Mode", "Extra"]].values.tolist() == [["mixed", "-"], ["clean", "fake_gan (6)"]]
    assert table["ES-test manual % (54,000)"].notna().tolist() == [True, False]


def test_classifier_and_wise_ft(root):
    from baselines import classifier, wise_ft

    fake_gan_run(root)
    out = root / "runs/baselines/cls/test_run"
    classifier.main(["--arch", "mobilenet_v2", "--no-pretrained", "--epochs", "1", "--batch", "4", "--res", "32",
                     "--workers", "0", "--device", "cpu", "--extra", "synthetic/fake_gan", "--extra-n", "6",
                     "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    assert res["n_train"] == {"tiny": 54, "es_real": 36, "fake_gan": 6}
    assert {"es_test", "tiny_clean", "vizwiz", "es_test/capture=auto"} <= set(res["test"])
    vz = pd.read_csv(out / "predictions_vizwiz.csv")
    assert set(vz.pred) <= set(LABEL.values())

    wise_ft.main(["--ckpt", str(out / "best.pt"), "--random-pretrained", "--alphas", "0,1", "--workers", "0",
                  "--device", "cpu"])
    table = pd.read_csv(out / "wise_ft.csv")
    assert table.alpha.tolist() == [0.0, 1.0] and "vizwiz_dev" in table


def test_calibration_statistics():
    from baselines.calibrate import cell_errors, image_stats

    flat = np.full((2, 16, 16, 3), 128, np.uint8)
    noisy = np.random.default_rng(0).integers(0, 255, (2, 16, 16, 3), dtype=np.uint8)
    s_flat, s_noisy = image_stats(flat), image_stats(noisy)
    assert s_flat[:, 1].max() == pytest.approx(0, abs=1e-6) and (s_noisy[:, 1] > 0.05).all()
    same = cell_errors({("l1", 1): s_flat[0]}, {("l1", 1): s_flat[0]})
    assert same["loss"] == 0 and same["brightness_abs"] == 0


FAKE_STEP = '''
import os, pathlib, sys, time
runs = pathlib.Path(os.environ["FAKE_RUNS"])
args = sys.argv[1:]
if args[0] == "-c":
    print(runs)
    sys.exit(0)
opt = lambda k: args[args.index(k) + 1] if k in args else None  # noqa: E731
mod = args[1]
tokens = runs / "running"
tokens.mkdir(parents=True, exist_ok=True)
me = tokens / str(os.getpid())
me.touch()
with open(runs / "counts", "a") as f:
    f.write(f"{len(list(tokens.iterdir()))}\\n")
time.sleep(0.5)
me.unlink()
if mod == "baselines.train":
    if (opt("--mode"), opt("--seed")) == ("flaws", "1"):
        sys.exit(3)
    run = runs / f"mobilenet_v3_tiny+es_{opt('--mode')}_s{opt('--seed')}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "summary.json").write_text("{}")
    (run / "best.pt").write_text("x")
    with open(runs / "workers", "a") as f:
        f.write(opt("--workers") + "\\n")
elif mod == "baselines.test":
    out = pathlib.Path(opt("--checkpoint")).parent if opt("--checkpoint") else runs / "pretrained_only"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"test_summary{'_' + opt('--tag') if opt('--tag') else ''}.json").write_text("{}")
elif mod == "baselines.collect":
    (runs / "baseline_results.md").write_text("table")
'''


def run_plan(tmp_path, **env):
    import os
    import subprocess
    import sys

    from camawaremoe.utils.paths import REPO_ROOT

    fake = tmp_path / "fake_step.py"
    fake.write_text(FAKE_STEP)
    runs = tmp_path / "runs"
    full = {**os.environ, "FAKE_RUNS": str(runs), "BASELINES_PY": f"{sys.executable} {fake}", **env}
    r = subprocess.run(["bash", "scripts/baselines_plan.sh"], cwd=REPO_ROOT, env=full, capture_output=True, text=True,
                       timeout=300)
    return r, runs


def test_plan_runs_models_in_parallel_and_still_catches_failures(tmp_path):
    r, runs = run_plan(tmp_path, JOBS="3", STEPS="train", WORKERS="5")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "3 model(s) at a time, 5 image-loading workers each" in r.stdout
    assert r.stdout.strip().splitlines()[-1].endswith("failed: train_flaws_s1")
    assert "START test_flaws_s1" not in r.stdout                       # a failed training skips its tests
    trained = sorted(p.name for p in runs.iterdir() if p.name.startswith("mobilenet"))
    assert len(trained) == 11 and all((runs / t / "test_summary.json").exists() for t in trained)
    counts = [int(x) for x in (runs / "counts").read_text().split()]
    assert 2 <= max(counts) <= 3                                       # in parallel, never more than JOBS
    assert set((runs / "workers").read_text().split()) == {"5"}
    assert not (runs / "pretrained_only/test_summary_manual.json").exists()   # STEPS=train: no manual tests

    again, _ = run_plan(tmp_path, JOBS="3", STEPS="train")             # a re-run only retries what failed
    assert again.stdout.count("START ") == 1 and "START train_flaws_s1" in again.stdout


def test_plan_one_at_a_time_with_manual_tests(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="clean_s0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [line.split()[3].rstrip(":") for line in r.stdout.splitlines() if " START " in line] == \
        ["train_clean_s0", "test_clean_s0", "manual_clean_s0"]
    assert max(int(x) for x in (runs / "counts").read_text().split()) == 1
