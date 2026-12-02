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
    train.main(["--mode", "augmix+mixed", "--seed", "1", "--experiment", "12", "--es-captures", "manual", *common])
    runs = root / "runs/baselines"
    plain = runs / "mobilenet_v3_tiny+es-all_mixed_s0"
    extra = runs / "mobilenet_v3_tiny+es-all_clean_s0_extra6_fake_gan"
    row12 = runs / "exp12_mobilenet_v3_s1"
    for run in (plain, extra, row12):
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

    test.main(["--pretrained-only", "--model", "resnet50", "--no-download", "--tests", "vizwiz", "--img-size", "32",
               "--workers", "0", "--device", "cpu"])
    assert (runs / "pretrained_only_resnet50/test_summary.json").exists()

    collect.main([])
    table = pd.read_csv(runs / "baseline_results.csv")
    assert table[["Experiment", "Model", "Training data", "Mode", "Extra"]].values.tolist() == [
        ["1a", "resnet50", "none (pretrained only)", "-", "-"],
        ["12", "mobilenet_v3", "tiny+es (manual)", "augmix+mixed", "-"],
        ["-", "mobilenet_v3", "tiny+es (manual + auto)", "mixed", "-"],
        ["-", "mobilenet_v3", "tiny+es (manual + auto)", "clean", "fake_gan (6)"]]
    assert table["ES-test manual % (54,000)"].notna().tolist() == [False, False, True, False]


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


FAKE_STEP = """
import os, pathlib, sys, time
runs, data = pathlib.Path(os.environ["FAKE_RUNS"]), pathlib.Path(os.environ["FAKE_DATA"])
args = sys.argv[1:]
if args[0] == "-c":
    print(runs)
    print(data)
    sys.exit(0)
if args[:2] == ["-m", "baselines.table"]:   # the table is read for real
    os.execv(sys.executable, [sys.executable, *args])
opt = lambda k: args[args.index(k) + 1] if k in args else None  # noqa: E731
mod = args[1]
tokens = runs / "running"
tokens.mkdir(parents=True, exist_ok=True)
ckpt = opt("--checkpoint")
who = opt("--model") or (pathlib.Path(ckpt).parent.name.split("_", 1)[1].rsplit("_s", 1)[0] if ckpt else mod)
tag = f"{opt('--experiment')}_s{opt('--seed')}" if mod == "baselines.train" else \
    (pathlib.Path(ckpt).parent.name[3:] if ckpt else "pretrained")
me, tmp = tokens / str(os.getpid()), tokens / f".{os.getpid()}"
tmp.write_text(who)
tmp.rename(me)


def together():
    out = []
    for tok in tokens.iterdir():
        try:
            out.append(tok.read_text()) if not tok.name.startswith(".") else None
        except FileNotFoundError:
            pass
    return sorted(out)


with open(runs / "counts", "a") as f:
    f.write(f"{len(together())}\\n")
with open(runs / "together", "a") as f:   # the models running as this step starts
    f.write(f"{mod.split('.')[1]} {tag}: {' '.join(together())}\\n")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0.2")))
me.unlink()
if mod == "baselines.train":
    if (opt("--experiment"), opt("--seed")) == ("2b", "1"):
        sys.exit(3)
    oom = runs / f"oom_{tag}"
    if os.environ.get("FAKE_OOM") == tag and (os.environ.get("FAKE_OOM_ALWAYS") or not oom.exists()):
        oom.touch()
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
        sys.exit(1)
    run = runs / f"exp{opt('--experiment')}_{opt('--model')}_s{opt('--seed')}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.txt").write_text(" ".join(args))
    (run / "summary.json").write_text("{}")
    (run / "best.pt").write_text("x")
    with open(runs / "workers", "a") as f:
        f.write(opt("--workers") + "\\n")
elif mod == "baselines.test":
    folder = "pretrained_only" + ("" if opt("--model") == "mobilenet_v3" else "_" + str(opt("--model")))
    out = pathlib.Path(opt("--checkpoint")).parent if opt("--checkpoint") else runs / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / f"test_summary{'_' + opt('--tag') if opt('--tag') else ''}.json").write_text("{}")
elif mod == "baselines.export":
    out = data / f"synthetic/systematic_{opt('--modes')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index_train.csv").write_text("path,label\\n")
elif mod == "baselines.collect":
    (runs / "baseline_results.md").write_text("table")
"""

GAN_SETS = ["gan_es_v2/gan_es_v2_pc150_p0", "gan_es_v2/gan_es_v2_pc150_p1",
            "cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2"]
DIFF_SETS = ["diff_es/diff_es_pc150_p0", "diff_es/diff_es_pc150_p1", "diff_vizwiz/diff_vizwiz_pc150_p2"]
MAIN_ROWS = ["2a", "2b", "2c", "3a", "3b", "3c", "4a", "4b", "4c", "5", "6a", "6b", "6c", "7a", "7b", "7c", "11", "12"]
CLEAN_ROWS = [f"{n}{m}" for n in (14, 15, 16, 19, 20) for m in "abc"]   # wave 2: clean mode, seed 0 only
ARCH = {"a": "resnet50", "b": "resnet152", "c": "mobilenet_v3"}


def arch_of(row):
    return ARCH.get(row[-1], "resnet50")   # rows 5, 11, 12: ResNet-50


def run_plan(tmp_path, sets=(), **env):
    """The plan with every step faked; sets: the synthetic sets (under synthetic/) that are finished."""
    import os
    import subprocess
    import sys

    from camawaremoe.utils.paths import REPO_ROOT

    fake = tmp_path / "fake_step.py"
    fake.write_text(FAKE_STEP)
    runs, data = tmp_path / "runs", tmp_path / "data"
    (data / "baselines/index").mkdir(parents=True, exist_ok=True)   # row 19's set: the Tiny index's train rows
    (data / "baselines/index/tiny_imagenet.csv").write_text("path,label,role\n")
    for s in sets:
        (data / "synthetic" / s).mkdir(parents=True, exist_ok=True)
        (data / "synthetic" / s / "index_train.csv").write_text("path,label\n")
    full = {**os.environ, "FAKE_RUNS": str(runs), "FAKE_DATA": str(data),
            "BASELINES_PY": f"{sys.executable} {fake}", **env}
    r = subprocess.run(["bash", "scripts/baselines_plan.sh"], cwd=REPO_ROOT, env=full, capture_output=True, text=True,
                       timeout=300)
    return r, runs


def started(stdout):
    return [line.split()[3].rstrip(":") for line in stdout.splitlines() if " START " in line]


def test_plan_runs_models_in_parallel_and_still_catches_failures(tmp_path):
    r, runs = run_plan(tmp_path, JOBS="3", STEPS="train", WORKERS="5")
    assert r.returncode == 1, r.stdout + r.stderr
    assert ("33 rows (69 runs), up to 3 run(s) at a time (resnet152 1, resnet50 2, mobilenet_v3 4; "
            "resnet152 never with resnet50; resnet152 last), 5 image-loading workers each") in r.stdout
    assert r.stdout.strip().splitlines()[-1].endswith("failed: train_2b_s1")
    assert "START test_2b_s1" not in r.stdout                          # a failed training skips its tests
    # No GAN or diffusion set made yet: rows 3, 4, 6, 7, 15 and 16 wait (not failures); 2, 5 (its export), 11, 12
    # run with 3 seeds, the clean rows 14, 19 and 20 with seed 0 only.
    ready, clean = ["2a", "2b", "2c", "5", "11", "12"], [f"{n}{m}" for n in (14, 19, 20) for m in "abc"]
    trained = sorted(p.name for p in runs.iterdir() if p.name.startswith("exp"))
    assert len(trained) == 3 * len(ready) - 1 + len(clean)
    assert all((runs / t / "test_summary.json").exists() for t in trained)
    assert {t.split("_")[0][3:] for t in trained} == set(ready + clean)
    assert not any(t.startswith("exp14a_") and not t.endswith("_s0") for t in trained)
    waiting = r.stdout.split("Waiting for their sets")[1].split("\n")[0]
    assert all(f"train_{row}_s{s}" in waiting for row in ("3a", "4b", "6c", "7a") for s in range(3))
    assert "train_15a_s0" in waiting and "train_16c_s0" in waiting and "train_15a_s1" not in waiting
    assert "train_2a" not in waiting
    for pre in ("pretrained_only", "pretrained_only_resnet50", "pretrained_only_resnet152"):
        assert (runs / pre / "test_summary.json").exists() and not (runs / pre / "test_summary_manual.json").exists()
    assert "--extra synthetic/systematic_mixed/index_train.csv" in (runs / "exp5_resnet50_s0/args.txt").read_text()
    assert "--mode augmix+mixed" in (runs / "exp12_resnet50_s2/args.txt").read_text()
    assert "--mode clean --seed 0" in (runs / "exp14a_resnet50_s0/args.txt").read_text()
    assert "--extra baselines/index/tiny_imagenet.csv" in (runs / "exp19c_mobilenet_v3_s0/args.txt").read_text()
    assert "--mode clean --seed 0 --workers 5 --extra synthetic/systematic_mixed/index_train.csv" in \
        (runs / "exp20b_resnet152_s0/args.txt").read_text()
    counts = [int(x) for x in (runs / "counts").read_text().split()]
    assert 2 <= max(counts) <= 3                                       # in parallel, never more than JOBS
    assert set((runs / "workers").read_text().split()) == {"5"}

    again, _ = run_plan(tmp_path, JOBS="3", STEPS="train")             # a re-run only retries what failed
    assert started(again.stdout) == ["train_2b_s1"]                    # (it fails again)


def test_plan_runs_a_row_once_its_sets_are_made(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS, ONLY="_s0", STEPS="train")
    assert r.returncode == 0 and "Waiting for their sets" not in r.stdout, r.stdout + r.stderr
    assert {p.name for p in runs.iterdir() if p.name.startswith("exp")} == \
        {f"exp{row}_{arch_of(row)}_s0" for row in MAIN_ROWS + CLEAN_ROWS}
    gan = ",".join(f"synthetic/{s}" for s in GAN_SETS)
    assert f"--extra {gan} --extra-mode none" in (runs / "exp3a_resnet50_s0/args.txt").read_text()
    assert "--extra-mode geometric" in (runs / "exp7b_resnet152_s0/args.txt").read_text()
    assert "diff_vizwiz_pc150_p2" in (runs / "exp7b_resnet152_s0/args.txt").read_text()
    assert "--mode clean --seed 0 --workers" in (runs / "exp15a_resnet50_s0/args.txt").read_text()
    assert f"--extra {gan} --extra-mode none" in (runs / "exp15a_resnet50_s0/args.txt").read_text()


def test_plan_optional_rows(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS[:1], OPTIONAL="1", ONLY="train_1", STEPS="train")
    assert "47 rows (99 runs)" in r.stdout, r.stdout + r.stderr
    # ONLY=train_1 picks rows 10x-19x; of row 10's diffusion parts only 10d's is made, so 16 and 18 wait too
    assert {p.name for p in runs.iterdir() if p.name.startswith("exp") and p.name.endswith("_s0")} == \
        {"exp10a_resnet50_s0", "exp10b_resnet50_s0", "exp10c_resnet50_s0", "exp10d_resnet50_s0",
         "exp11_resnet50_s0", "exp12_resnet50_s0", "exp13b_resnet152_s0", "exp13c_mobilenet_v3_s0"} | \
        {f"exp{n}{m}_{ARCH[m]}_s0" for n in (14, 15, 17, 19) for m in "abc"}
    assert "WAIT  train_10f_s0" in r.stdout and "WAIT  train_18b_s0" in r.stdout
    assert not (runs / "exp17a_resnet50_s1").exists()                  # rows 17 and 18: seed 0 only
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    # Required runs before optional ones, within the models that go first and within the ResNet-152s (last)
    pos = {s: i for i, s in enumerate(trains)}
    assert pos["train_19c_s0"] < pos["train_10a_s0"] < pos["train_14b_s0"] < pos["train_13b_s0"] < pos["train_17b_s0"]


def test_plan_one_at_a_time_with_manual_tests(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="2a_s0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["train_2a_s0", "test_2a_s0", "manual_2a_s0"]
    assert max(int(x) for x in (runs / "counts").read_text().split()) == 1


def together(runs):
    """[(step, tag, [models running as it started])] from the fake steps."""
    out = []
    for line in (runs / "together").read_text().splitlines():
        head, models = line.split(": ")
        step, tag = head.split()
        out.append((step, tag, models.split()))
    return out


def test_plan_keeps_big_models_apart_and_packs_small_ones(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS, ONLY="_s0", STEPS="train", FAKE_SLEEP="0.4")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "up to 4 run(s) at a time" in r.stdout                      # the default
    snaps = [m for _, _, m in together(runs)]
    for m in snaps:
        assert m.count("resnet152") <= 1 and not ("resnet152" in m and "resnet50" in m), m
        assert m.count("resnet50") <= 2 and m.count("mobilenet_v3") <= 4 and len(m) <= 4, m
    assert any(m.count("resnet50") == 2 for m in snaps)
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    rows = [s.split("_")[1] for s in trains]
    big = [i for i, row in enumerate(rows) if arch_of(row) == "resnet152"]
    mid = [i for i, row in enumerate(rows) if arch_of(row) == "resnet50"]
    assert max(mid) < min(big)                                         # ResNet-152s last, after every ResNet-50
    assert rows.index("12") < rows.index("14a") and rows.index("7b") < rows.index("14b")   # wave 1, then wave 2


def test_plan_retries_out_of_memory_alone_once(tmp_path):
    r, runs = run_plan(tmp_path, FAKE_OOM="2c_s0", ONLY="_s0", STEPS="train")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OOM   train_2c_s0" in r.stdout and started(r.stdout).count("train_2c_s0") == 2
    assert (runs / "exp2c_mobilenet_v3_s0/test_summary.json").exists()
    retry = [m for step, tag, m in together(runs) if (step, tag) == ("train", "2c_s0")][-1]
    assert retry == ["mobilenet_v3"]                                   # nothing else running

    (tmp_path / "always").mkdir()
    again, _ = run_plan(tmp_path / "always", FAKE_OOM="2c_s0", FAKE_OOM_ALWAYS="1", ONLY="2c_s0", STEPS="train")
    assert again.returncode == 1 and again.stdout.strip().splitlines()[-1].endswith("failed: train_2c_s0")


def test_progress_eta_follows_the_limits():
    from baselines.progress import Row, Run, eta_seconds, read_rules

    limits, apart = read_rules()
    assert limits == {"resnet152": 1, "resnet50": 2, "mobilenet_v3": 4} and apart == [("resnet152", "resnet50")]

    def run(model, hours):
        return Run(Row("x", model), 0, None, [], state="queued", left=hours * 3600)

    four_mobilenets = [run("mobilenet_v3", 1) for _ in range(4)]
    assert eta_seconds(four_mobilenets, 4, limits, apart) == 3600
    two_big = [run("resnet152", 1), run("resnet152", 1)]
    assert eta_seconds(two_big, 4, limits, apart) == 2 * 3600          # one at a time
    mixed = two_big + [run("resnet50", 1), run("resnet50", 1)]
    assert eta_seconds(mixed, 4, limits, apart) == 3 * 3600            # 2 h of ResNet-152, then the ResNet-50 pair
    small = [run("mobilenet_v3", 1) for _ in range(4)]
    assert eta_seconds(two_big + small, 4, limits, apart) == 2 * 3600  # MobileNets fit next to the ResNet-152s
    assert eta_seconds(two_big + small, 4, limits, apart, ["resnet152"]) == 3 * 3600   # unless those go last


def test_augmix_modes(root):
    import torch

    from baselines.data import TinyAugmented, tiny_from_index

    items, _ = tiny_from_index()
    photo = np.asarray(Image.open(items[0][0]).convert("RGB"))
    torch.manual_seed(0)
    x, _, info = TinyAugmented(items[:1], "augmix")[0]
    assert np.asarray(x).shape == photo.shape and not np.array_equal(np.asarray(x), photo) and info["flaw"] == "clean"
    torch.manual_seed(0)
    assert np.array_equal(np.asarray(TinyAugmented(items[:1], "augmix")[0][0]), np.asarray(x))  # torch's seed
    flaws = {TinyAugmented(items[:6], "augmix+mixed", fixed=True, seed=3)[i][2]["flaw"] for i in range(6)}
    assert flaws - {"clean"}  # our damage still goes on first, and is recorded


def test_train_uses_auto_es_photos_unless_told_not_to(root):
    from baselines.data import es_rows

    both, manual = es_rows("train"), es_rows("train", "manual")
    assert set(both.capture) == {"auto", "manual"} and len(manual) < len(both)


def test_progress_table_matches_the_plan():
    from baselines.progress import read_table

    rows = read_table()
    assert [r.row for r in rows if r.pretrained] == ["1a", "1b", "1c"]
    assert [r.row for r in rows if not r.pretrained and not r.optional] == MAIN_ROWS + CLEAN_ROWS
    by = {r.row: r for r in rows}
    assert by["3a"].extra == [f"synthetic/{s}" for s in GAN_SETS] and by["7b"].extra_mode == "geometric"
    assert by["5"].extra == ["synthetic/systematic_mixed/index_train.csv"] and by["12"].mode == "augmix+mixed"
    assert sorted(r.row for r in rows if r.optional) == ["10a", "10b", "10c", "10d", "10e", "10f", "13b", "13c",
                                                          "17a", "17b", "17c", "18a", "18b", "18c"]
    assert by["2a"].seeds == (0, 1, 2) and by["2a"].wave == 1 and by["14b"].seeds == (0,) and by["14b"].wave == 2
    assert by["14a"].mode == "clean" and by["20c"].extra == ["synthetic/systematic_mixed/index_train.csv"]
    assert by["19a"].extra == ["baselines/index/tiny_imagenet.csv"] and by["18c"].extra_mode == "geometric"
    assert by["10d"].extra == [f"synthetic/{DIFF_SETS[0]}"] and by["11"].mode == "augmix" and by["2a"].mode == "mixed"


def test_table_plan_lines_and_overview():
    from baselines.table import overview, plan_lines

    lines = plan_lines()
    assert "set tiny_hand_damaged synthetic/systematic_mixed/index_train.csv made_by_plan" in lines
    assert "row 6a resnet50 mixed gan1_es_manual,gan1_es_auto,gan2_vizwiz geometric 0,1,2 1" in lines
    assert "row 13c mobilenet_v3 augmix - none 0,1,2 1 optional" in lines and "pretrained 1b resnet152" in lines
    assert "row 14a resnet50 clean - none 0 2" in lines and "last resnet152" in lines
    assert "row 18b resnet152 clean diff_es_manual,diff_es_auto,diff_vizwiz geometric 0 2 optional" in lines
    assert lines.index("limit resnet152 1") < lines.index("limit resnet50 2")
    text = overview()
    assert "Is it the generator, or just 90k more images?" in text and "compare with 3a, 4a" in text
    assert "gan2 (trained on tiny_train, vizwiz_pool, unconfirmed)" in text
    assert "(seed 0, wave 2)" in text and "damage      none (clean) on Tiny" in text


@pytest.mark.parametrize("change, error", [
    (lambda t: t["experiments"][2].update(trains_on=["tiny_train", "es_train_scenes", "gan9"]), "unknown name 'gan9'"),
    (lambda t: t["experiments"][1].update(trains_on=["tiny_train"]), "must train on es_train_scenes"),
    (lambda t: t["experiments"][1].update(damage=["augmix", "ours"]), "isn't one the trainer has"),
    (lambda t: t["experiments"][1].update(extra_damage=["blur"]), "unknown damage 'blur'"),
    (lambda t: t["generators"]["gan1"]["trained_on"].update(data=["imagenet"]), "unknown name 'imagenet'"),
    (lambda t: t["data"]["gan2_vizwiz"].update(generator="gan3"), "unknown name 'gan3'"),
    (lambda t: t["experiments"][1].update(seeds=[0, 0]), "seeds must be distinct"),
])
def test_table_rejects_unknown_names_and_impossible_runs(tmp_path, change, error):
    import yaml

    from baselines.table import TABLE, read_table

    t = yaml.safe_load(TABLE.read_text())
    change(t)
    bad = tmp_path / "experiments.yaml"
    bad.write_text(yaml.safe_dump(t))
    with pytest.raises(ValueError, match=error):
        read_table(bad)


def test_progress_bar():
    from baselines.progress import bar

    assert bar(0, 10) == "░" * 10 and bar(1, 10) == "█" * 10 and bar(2, 10) == "█" * 10
    assert bar(0.45, 10) == "████▌░░░░░" and all(len(bar(f / 37, 10)) == 10 for f in range(38))


def test_plan_writes_step_status_for_the_board(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="2a_s0", STEPS="train", JOBS="2")
    assert r.returncode == 0, r.stdout + r.stderr
    status = runs / "logs/status"
    assert (status / "train_2a_s0").read_text().split()[0] == "ok"
    state = dict(line.split("=", 1) for line in (runs / "logs/plan_state").read_text().splitlines())
    assert state["jobs"] == "2" and state["steps"] == "train" and state["optional"] == ""
    assert state["limits"] == "resnet152:1,resnet50:2,mobilenet_v3:4" and state["apart"] == "resnet152+resnet50"
    assert state["last"] == "resnet152"


def test_progress_board(tmp_path):
    import os
    import time

    from baselines import progress

    runs, data, now = tmp_path / "runs", tmp_path / "data", time.time()
    logs = runs / "logs"
    (logs / "status").mkdir(parents=True)
    (logs / "plan_state").write_text(f"pid={os.getpid()}\njobs=2\nsteps=train,manual\noptional=\n")

    def finished(folder, steps, minutes, score):
        (runs / folder).mkdir(parents=True)
        for f in ("summary.json", "test_summary_manual.json"):
            (runs / folder / f).write_text("{}")
        (runs / folder / "test_summary.json").write_text(json.dumps({"es_test_auto": {"overall": score}}))
        for step, m in zip(steps, minutes, strict=True):
            (logs / "status" / step).write_text(f"ok {now - 9000} {now - 9000 + m * 60}")

    finished("exp2a_resnet50_s0", ["train_2a_s0", "test_2a_s0", "manual_2a_s0"], [60, 5, 20], 53.4)
    (runs / "exp2a_resnet50_s1").mkdir()
    (logs / "status/train_2a_s1").write_text(f"running {now - 1800}")
    (logs / "train_2a_s1.log").write_text("  epoch 3 step 351/702  loss 2.0  (900s, 0.4 s/step)\n")
    (logs / "status/train_11_s0").write_text(f"fail 1 {now - 100} {now - 50}")
    for s in GAN_SETS:  # the GAN set is made; the diffusion set isn't
        (data / "synthetic" / s).mkdir(parents=True)
        (data / "synthetic" / s / "index_train.csv").write_text("x")

    all_runs, state = progress.collect_runs(runs=runs, data=data, now=now)
    get = {(r.row.row, r.seed): r for r in all_runs}
    assert get["2a", 0].state == "done" and get["2a", 0].score == 53.4
    running = get["2a", 1]
    assert running.state == "running" and running.detail == "ep 3/5"
    assert abs(running.frac - 0.5 * 60 / 85) < 0.01             # half its training (60 of its 85 min)
    assert 1500 < running.left < 3600 + 25 * 60                 # its own speed for training, + test and manual
    assert get["2a", 2].state == "queued" and get["2a", 2].left == 85 * 60 and not get["2a", 2].guessed
    assert get["3a", 0].state == "queued" and get["4a", 0].state == "waiting"
    assert get["11", 0].state == "failed" and get["11", 0].detail == "train_11_s0"
    assert get["2b", 0].guessed                                 # no ResNet-152 step has finished yet
    assert ("10a", 0) not in get                                # optional rows only with OPTIONAL=1
    assert ("14a", 0) in get and ("14a", 1) not in get             # a row only has its own seeds

    text = progress.render(all_runs, state, color=False, now=now, width=120)
    assert "plan running · up to 2 at a time · now 1 resnet50" in text and "ETA ~" in text
    assert "✓ 53.4" in text and "ep 3/5" in text and "✗ failed" in text and "waiting for sets" in text
    assert "diff_es_pc150_p0" in text.split("Waiting for these sets")[1] and "train_11_s0" in text
    assert "\033[" not in text and "\033[" in progress.render(all_runs, state, color=True, now=now)
    row14 = next(line for line in text.splitlines() if line.startswith("14a "))
    assert row14.count("queued") == 1                           # one seed, the other columns blank

    (logs / "plan_state").write_text("pid=999999999\njobs=2\nsteps=train,manual\n")   # the plan has stopped
    stopped = {(r.row.row, r.seed): r for r in progress.collect_runs(runs=runs, data=data, now=now)[0]}
    assert stopped["2a", 1].state == "queued"
    assert "plan not running" in progress.render(*progress.collect_runs(runs=runs, data=data, now=now), now=now)
