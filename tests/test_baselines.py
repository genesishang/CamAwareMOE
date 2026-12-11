"""The Tiny ImageNet baselines (baselines/) on a tiny fake data root, on the CPU, with random weights."""

import argparse
import json
import re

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


def test_set_names():
    from baselines.common import set_name
    assert set_name("synthetic/systematic_mixed/index_train.csv") == "systematic_mixed"
    assert set_name("synthetic/gan_es_v2/gan_es_v2_pc150_p0/") == "gan_es_v2_pc150_p0"
    assert set_name("/some/where/my_set.csv") == "my_set"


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
    test.main(["--checkpoint", str(plain / "best.pt"), "--tests", "vizwiz_200", "--tag", "vizwiz200",
               "--img-size", "32", "--workers", "0", "--device", "cpu"])
    v200 = json.loads((plain / "test_summary_vizwiz200.json").read_text())["vizwiz_200"]
    assert v200["n_images"] == 3 and v200["n_classes"] == 200 and "overall" in v200
    assert "vizwiz" in json.loads((plain / "test_summary.json").read_text())  # the 55-class score is kept
    manual = json.loads((plain / "test_summary_manual.json").read_text())
    assert manual["es_test_manual"]["n_images"] == 6 and set(manual["es_tune"]["by_capture"]) == {"auto", "manual"}
    test.main(["--checkpoint", str(plain / "best.pt"), "--tests", "vizwiz200", "--tag", "vizwiz200",
               "--img-size", "32", "--workers", "0", "--device", "cpu"])
    # the alias is saved under the canonical name
    all200 = json.loads((plain / "test_summary_vizwiz200.json").read_text())["vizwiz_200"]
    assert all200["n_images"] == 3 and all200["n_classes"] == 200
    assert set(all200["by_flag"]) == {"BLR", "none", "unknown"}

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
    assert table["VizWiz % (200 classes)"].notna().tolist() == [False, False, True, False]
    flaws = pd.read_csv(runs / "baseline_results_vizwiz_flaws.csv")   # row 12 was never tested: no line
    assert flaws[["Experiment", "Mode", "Classes"]].values.tolist() == [
        ["1a", "-", 55], ["-", "mixed", 55], ["-", "mixed", 200], ["-", "clean", 55]]
    assert flaws["BLR %"].notna().all() and flaws["DRK %"].isna().all()
    assert "## VizWiz accuracy per flaw" in (runs / "baseline_results.md").read_text()


def test_collect_vizwiz_flaws(tmp_path):
    """Per-flaw table: mean over seeds, the change from photos flagged none, the flaw that hurts most."""
    from baselines import collect

    def run(seed, blr, drk):
        by = {"none": {"accuracy": 40.0, "n_images": 100}, "BLR": {"accuracy": blr, "n_images": 50},
              "DRK": {"accuracy": drk, "n_images": 20}, "unknown": {"accuracy": 35.0, "n_images": 300}}
        return {"experiment": "2d", "model": "moe", "train_data": "tiny+es", "mode": "flaws", "extra": "",
                "seed": seed, "vizwiz": 38.0, "n_vizwiz": 470, "vizwiz_by_flag": by}

    lines, sizes = collect.flaw_table([run(0, 30.0, 36.0), run(1, 32.0, 38.0)])
    assert len(lines) == 1 and sizes == {"none": 100, "BLR": 50, "DRK": 20, "unknown": 300}
    line = lines[0]
    assert line["Classes"] == "55" and line["Seeds"] == "0,1"
    assert line["BLR %"] == "31.0 ± 1.4 (−9.0)" and line["BLR drop"] == -9.0 and line["DRK drop"] == -3.0
    assert line["FRM %"] == "" and line["FRM drop"] == ""
    assert line["Hurts most"] == "BLR blur"
    md = collect.write_flaws([run(0, 30.0, 36.0)], tmp_path)
    assert "| 2d | moe |" in "\n".join(md) and "BLR blur 50" in "\n".join(md)
    assert (tmp_path / "baseline_results_vizwiz_flaws.csv").exists()
    assert collect.write_flaws([], tmp_path) == [] and not (tmp_path / "baseline_results_vizwiz_flaws.csv").exists()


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
import json, os, pathlib, sys, time
runs, data = pathlib.Path(os.environ["FAKE_RUNS"]), pathlib.Path(os.environ["FAKE_DATA"])
args = sys.argv[1:]
if args[0] == "-c":
    print(runs)
    print(data)
    sys.exit(0)
if args[:2] in (["-m", "baselines.table"], ["-m", "baselines.pick_best"]):   # the table and the pick are real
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
    # ES-tune auto: 3d scores best, so baselines.pick_best picks the GAN data for rows 8 / 9
    score = 50 + (5 if opt("--experiment") == "3d" else 0) + int(opt("--seed"))
    (run / "summary.json").write_text(json.dumps({"es_tune_full": {"auto": score}}))
    (run / "best.pt").write_text("x")
    with open(runs / "workers", "a") as f:
        f.write(opt("--workers") + "\\n")
elif mod == "baselines.test":
    folder = "pretrained_only" + ("" if opt("--model") == "mobilenet_v3" else "_" + str(opt("--model")))
    out = pathlib.Path(opt("--checkpoint")).parent if opt("--checkpoint") else runs / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / f"test_summary{'_' + opt('--tag') if opt('--tag') else ''}.json").write_text("{}")
    (out / f"test_args{'_' + opt('--tag') if opt('--tag') else ''}.txt").write_text(" ".join(args))
elif mod == "baselines.export":
    out = data / f"synthetic/systematic_{opt('--modes')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index_train.csv").write_text("path,label\\n")
elif mod == "baselines.collect":
    (runs / "baseline_results.md").write_text("table")
elif mod == "baselines.es_flaws":
    pathlib.Path(opt("--out")).write_text('{"rates": {}}')
elif mod == "baselines.vizwiz_qa":
    (data / "baselines/index/vizwiz_qa.csv").write_text("path,label,wnid,teacher_prob,role\\n")
"""

GAN_SETS = ["gan_es_v2/gan_es_v2_pc150_p0", "gan_es_v2/gan_es_v2_pc150_p1",
            "cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2"]
DIFF_SETS = ["diff_es/diff_es_pc150_p0", "diff_es/diff_es_pc150_p1", "diff_vizwiz/diff_vizwiz_pc150_p2"]
MAIN_ROWS = ["2a", "2b", "2c", "2d", "3a", "3b", "3c", "3d", "4a", "4b", "4c", "4d", "5", "5d", "6a", "6b", "6c",
             "7a", "7b", "7c", "11", "12"]
CFIX_ROWS = ["cfix_warm", "cfix_bal", "cfix_noise", "cfix_shared", "cfix_cap", "cfix_all"]   # row cfix: MoEs, seed 0
# wave 2: clean mode
CLEAN_ROWS = [f"{n}{m}" for n in (14, 15, 16) for m in "abcd"] + [f"{n}{m}" for n in (19, 20) for m in "abc"] + \
    ["20d"] + [f"{n}{m}" for n in (21, 22) for m in "abcd"] + [f"tune{i}" for i in range(1, 9)] + \
    CFIX_ROWS + \
    ["blv_a", "blv_d", "blv_t", "unseen_d", "unseen_t", "hard_t", "vizqa_a", "vizqa_c"]
BLV_MOE = ["blv_d", "blv_t"]   # row blv: BLV flaws on the ES training photos, no sets needed, 3 seeds
HARD_MOE = ["hard_t"]   # row hard: row blv's data, hard flaw routing, 3 seeds
UNSEEN_MOE = ["unseen_d", "unseen_t"]   # row unseen: row blv's MoEs without the 55 VizWiz classes, 3 seeds
VIZQA = ["vizqa_a", "vizqa_c"]   # row vizqa: VizWiz QA photos alone, teacher labels (its step makes them), 3 seeds
TUNE_ROWS = [f"tune{i}" for i in range(1, 9)]   # row 23, the MoE tuning grid on row 20's data, seed 0
HAND_V2 = "systematic_v2_mixed"   # row 21's set (version 2 of the flaws), made before the plan
HAND_V3 = "systematic_v3_mixed"   # row 22's (version 3)
MOE_ABLATIONS = ["8", "9a", "9b", "9c"]   # wave 3: on the data of the best of 2d / 3d / 4d
ARCH = {"a": "resnet50", "b": "resnet152", "c": "mobilenet_v3", "d": "moe"}


def arch_of(row):
    # rows 5, 11, 12: ResNet-50
    moe_rows = MOE_ABLATIONS + TUNE_ROWS + CFIX_ROWS + BLV_MOE + HARD_MOE + UNSEEN_MOE
    return "moe" if row in moe_rows else ARCH.get(row[-1], "resnet50")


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
            "BASELINES_PY": f"{sys.executable} {fake}", "ES_RATES": str(tmp_path / "es_blv_rates.json"), **env}
    r = subprocess.run(["bash", "scripts/baselines_plan.sh"], cwd=REPO_ROOT, env=full, capture_output=True, text=True,
                       timeout=300)
    return r, runs


def started(stdout):
    return [line.split()[3].rstrip(":") for line in stdout.splitlines() if " START " in line]


def test_plan_runs_models_in_parallel_and_still_catches_failures(tmp_path):
    r, runs = run_plan(tmp_path, JOBS="3", STEPS="train", WORKERS="5")
    assert r.returncode == 1, r.stdout + r.stderr
    assert ("75 rows (197 runs), up to 3 run(s) at a time (resnet152 1, resnet50 2, moe 2, mobilenet_v3 4, "
            "resnet50_film 2; resnet152 never with resnet50; resnet152 never with moe; resnet152 never with "
            "resnet50_film; resnet152 last), 5 image-loading workers each") \
        in r.stdout
    assert r.stdout.strip().splitlines()[-1].endswith("failed: train_2b_s1")
    assert "START test_2b_s1" not in r.stdout                          # a failed training skips its tests
    # No GAN or diffusion set made yet: rows 3, 4, 6, 7, 15 and 16 wait (not failures); 2, 5 (its export), 11, 12
    # run with 3 seeds, and so do the clean rows 14, 19 and 20 (14d and 20d too) and rows blv and unseen; only row
    # 23's grid (tune1-8) has seed 0 alone: a run's own seeds.
    ready = ["2a", "2b", "2c", "2d", "5", "5d", "11", "12"]
    clean = [f"{n}{m}" for n in (14, 19, 20) for m in "abc"]
    trained = sorted(p.name for p in runs.iterdir() if p.name.startswith("exp"))
    assert len(trained) == 3 * len(ready) - 1 + 3 * len(clean) + 3 + 3 + len(TUNE_ROWS) + len(CFIX_ROWS) + 9 + 3 + 6 + 6
    assert all((runs / t / "test_summary.json").exists() for t in trained)
    row_of = lambda t: re.fullmatch(r"exp(.+)_(resnet50|resnet152|mobilenet_v3|moe)_s\d+", t).group(1)  # noqa: E731
    assert {row_of(t) for t in trained} == set(ready + clean + ["14d", "20d"] + TUNE_ROWS + CFIX_ROWS + ["blv_a"]
                                               + BLV_MOE + HARD_MOE + UNSEEN_MOE + VIZQA)
    assert "--es-flaws=blv --moe-flaw-routing=hard" in (runs / "exphard_t_moe_s2/args.txt").read_text()
    assert "--es-flaws=blv --moe-flaw-teacher" in (runs / "expblv_t_moe_s2/args.txt").read_text()
    assert "exp14a_resnet50_s2" in trained
    assert "exp14d_moe_s2" in trained and not any(t.startswith("exptune1_") and not t.endswith("_s0") for t in trained)
    waiting = r.stdout.split("Waiting for their sets")[1].split("\n")[0]
    assert all(f"train_{row}_s{s}" in waiting for row in ("3a", "4b", "6c", "7a") for s in range(3))
    assert "train_15a_s1" in waiting and "train_16d_s0" in waiting and "train_16d_s2" in waiting
    assert "train_2a" not in waiting
    assert all(f"train_{n}{m}_s{s}" in waiting for n in (21, 22) for m in "abcd" for s in range(3))  # MoE too: 3 seeds
    # rows 8 / 9 wait for the pick: 3d and 4d can't train without their sets
    no_pick = r.stdout.split("Waiting for the pick of their data")[1].split("\n")[0]
    assert all(f"train_{row}_s{s}" in no_pick for row in MOE_ABLATIONS for s in range(3))
    assert not (runs / "moe_pick.json").exists()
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
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS + [HAND_V2, HAND_V3], ONLY="_s0", STEPS="train")
    assert r.returncode == 0 and "Waiting for their sets" not in r.stdout, r.stdout + r.stderr
    assert "Waiting for the pick" in r.stdout                          # only seed 0 of 2d / 3d / 4d: no pick
    assert {p.name for p in runs.iterdir() if p.name.startswith("exp")} == \
        {f"exp{row}_{arch_of(row)}_s0" for row in MAIN_ROWS + CLEAN_ROWS}
    gan = ",".join(f"synthetic/{s}" for s in GAN_SETS)
    assert f"--extra {gan} --extra-mode none" in (runs / "exp3a_resnet50_s0/args.txt").read_text()
    assert "--extra-mode geometric" in (runs / "exp7b_resnet152_s0/args.txt").read_text()
    assert "diff_vizwiz_pc150_p2" in (runs / "exp7b_resnet152_s0/args.txt").read_text()
    assert "--mode clean --seed 0 --workers" in (runs / "exp15a_resnet50_s0/args.txt").read_text()
    assert f"--extra {gan} --extra-mode none" in (runs / "exp15a_resnet50_s0/args.txt").read_text()
    args21 = (runs / "exp21d_moe_s0/args.txt").read_text()
    assert "--mode clean --seed 0" in args21 and f"--extra synthetic/{HAND_V2}/index_train.csv" in args21
    args22 = (runs / "exp22b_resnet152_s0/args.txt").read_text()
    assert "--mode clean --seed 0" in args22 and f"--extra synthetic/{HAND_V3}/index_train.csv" in args22


def test_plan_optional_rows(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS[:1], OPTIONAL="1", ONLY="train_1", STEPS="train")
    assert "90 rows (242 runs)" in r.stdout, r.stdout + r.stderr
    # ONLY=train_1 picks rows 10x-19x; of row 10's diffusion parts only 10d's is made, so 16 and 18 wait too
    assert {p.name for p in runs.iterdir() if p.name.startswith("exp") and p.name.endswith("_s0")} == \
        {"exp10a_resnet50_s0", "exp10b_resnet50_s0", "exp10c_resnet50_s0", "exp10d_resnet50_s0",
         "exp11_resnet50_s0", "exp12_resnet50_s0", "exp13b_resnet152_s0", "exp13c_mobilenet_v3_s0"} | \
        {f"exp{n}{m}_{ARCH[m]}_s0" for n in (14, 15, 17, 19) for m in "abc"} | {"exp14d_moe_s0", "exp15d_moe_s0"}
    assert "WAIT  train_10f_s0" in r.stdout and "WAIT  train_18b_s0" in r.stdout
    assert (runs / "exp17a_resnet50_s2").exists() and (runs / "exp15d_moe_s2").exists()   # 15d: 3 seeds
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    # Optional rows in their place in the table's order, within the models that go first and within the
    # ResNet-152s (last)
    pos = {s: i for i, s in enumerate(trains)}
    assert pos["train_10a_s0"] < pos["train_11_s0"] < pos["train_19c_s0"] < pos["train_13b_s0"] \
        < pos["train_14b_s0"] < pos["train_17b_s0"]


def test_plan_counts_the_blv_rates_once_before_row_blv(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="blv_t_s0", STEPS="train")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["es_rates", "train_blv_t_s0", "test_blv_t_s0"]
    assert (tmp_path / "es_blv_rates.json").exists()
    assert "--es-flaws=blv --moe-flaw-teacher" in (runs / "expblv_t_moe_s0/args.txt").read_text()
    again, _ = run_plan(tmp_path, ONLY="blv_a_s1", STEPS="train")
    assert started(again.stdout) == ["train_blv_a_s1", "test_blv_a_s1"] and "SKIP  es_rates" in again.stdout
    other, _ = run_plan(tmp_path, ONLY="2a_s0", STEPS="train")       # rows without BLV flaws never count them
    assert "es_rates" not in other.stdout



def test_plan_only_takes_several_names(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="blv_d_s1,unseen_t_s0", STEPS="train")
    assert r.returncode == 0, r.stdout + r.stderr
    trained = {p.name for p in runs.glob("exp*") if (p / "summary.json").exists()}
    assert trained == {"expblv_d_moe_s1", "expunseen_t_moe_s0"}, trained

def test_plan_tests_row_unseen_on_es_only(tmp_path):
    """Row unseen trains without the 55 VizWiz classes: its test step leaves the VizWiz tests out (baselines.test
    refuses them), row blv's keeps them."""
    r, runs = run_plan(tmp_path, ONLY="unseen_t_s0", STEPS="train")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["es_rates", "train_unseen_t_s0", "test_unseen_t_s0"]
    assert "--es-flaws=blv --classes=no_vizwiz --moe-flaw-teacher" in \
        (runs / "expunseen_t_moe_s0/args.txt").read_text()
    test_args = (runs / "expunseen_t_moe_s0/test_args.txt").read_text()
    assert "--tests es_test_auto " in test_args and "vizwiz" not in test_args
    blv, runs = run_plan(tmp_path, ONLY="blv_d_s0", STEPS="train")
    assert "--tests es_test_auto,vizwiz " in (runs / "expblv_d_moe_s0/test_args.txt").read_text()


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
        assert m.count("moe") <= 2 and not ("resnet152" in m and "moe" in m), m
    assert any(m.count("resnet50") == 2 for m in snaps)
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    rows = [s.split("_")[1] for s in trains]
    big = [i for i, row in enumerate(rows) if arch_of(row) == "resnet152"]
    mid = [i for i, row in enumerate(rows) if arch_of(row) == "resnet50"]
    assert max(mid) < min(big)                                         # ResNet-152s last, after every ResNet-50
    assert rows.index("12") < rows.index("14a") and rows.index("7b") < rows.index("14b")   # wave 1, then wave 2


def test_plan_runs_in_the_tables_order_each_runs_seeds_together(tmp_path):
    r, _ = run_plan(tmp_path, JOBS="1", STEPS="train", ONLY="train_14c,train_12_,train_14a,train_11_")
    assert r.returncode == 0, r.stdout + r.stderr
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    assert trains == [f"train_{row}_s{s}" for row in ("11", "12", "14a", "14c") for s in range(3)]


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
    assert limits == {"resnet152": 1, "resnet50": 2, "moe": 2, "mobilenet_v3": 4, "resnet50_film": 2}
    assert apart == [("resnet152", "resnet50"), ("resnet152", "moe"), ("resnet152", "resnet50_film")]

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
    assert [r.row for r in rows if not r.pretrained and not r.optional] == MAIN_ROWS + CLEAN_ROWS + MOE_ABLATIONS
    by = {r.row: r for r in rows}
    assert by["3a"].extra == [f"synthetic/{s}" for s in GAN_SETS] and by["7b"].extra_mode == "geometric"
    assert by["5"].extra == ["synthetic/systematic_mixed/index_train.csv"] and by["12"].mode == "augmix+mixed"
    assert sorted(r.row for r in rows if r.optional) == ["10a", "10b", "10c", "10d", "10e", "10f", "13b", "13c",
                                                          "17a", "17b", "17c", "18a", "18b", "18c", "film_a"]
    assert by["film_a"].model == "resnet50_film" and by["film_a"].mode == "mixed" and by["film_a"].extra == []
    assert by["2a"].seeds == (0, 1, 2) and by["2a"].wave == 1 and by["14b"].seeds == (0, 1, 2) and by["14b"].wave == 2
    assert by["14a"].mode == "clean" and by["20c"].extra == ["synthetic/systematic_mixed/index_train.csv"]
    assert by["19a"].extra == ["baselines/index/tiny_imagenet.csv"] and by["18c"].extra_mode == "geometric"
    assert by["10d"].extra == [f"synthetic/{DIFF_SETS[0]}"] and by["11"].mode == "augmix" and by["2a"].mode == "mixed"
    assert by["3d"].model == "moe" and by["3d"].extra == by["3a"].extra and by["3d"].moe == {}
    assert by["16d"].seeds == (0, 1, 2) and by["16d"].wave == 2 and by["16d"].mode == "clean"
    assert by["20d"].model == "moe" and by["20d"].seeds == (0, 1, 2)
    assert by["20d"].wave == 2 and by["20d"].mode == "clean"
    assert by["20d"].extra == by["20a"].extra == ["synthetic/systematic_mixed/index_train.csv"]
    assert by["21d"].model == "moe" and by["21d"].seeds == (0, 1, 2)
    assert by["21b"].wave == 2 and by["21c"].mode == "clean"
    assert by["21a"].extra == by["21d"].extra == [f"synthetic/{HAND_V2}/index_train.csv"]
    assert by["22d"].model == "moe" and by["22d"].seeds == (0, 1, 2) and by["22a"].wave == 2
    assert by["22c"].mode == "clean" and by["22b"].extra == [f"synthetic/{HAND_V3}/index_train.csv"]
    assert by["8"].pick_from == ("2d", "3d", "4d") and by["8"].wave == 3 and by["8"].moe == {"gates": "fixed"}
    assert by["9a"].train_args == ["--moe-settings=none"] and by["9c"].train_args == ["--moe-flaw-labels"]
    grid = {str(by[f"tune{i}"].train_args) for i in range(1, 9)}
    assert len(grid) == 8 and by["tune3"].train_args == ["--moe-nudge=0.05", "--moe-balance-weight=0.001"]
    assert by["tune4"].moe == {"nudge": 0.05} and by["tune1"].extra == by["20d"].extra and by["tune1"].seeds == (0,)
    assert by["blv_a"].mode == by["blv_t"].mode == "clean" and by["blv_d"].extra == []
    assert by["blv_t"].seeds == (0, 1, 2) and by["blv_t"].wave == 2
    assert by["blv_a"].train_args == by["blv_d"].train_args == ["--es-flaws=blv"]
    assert by["blv_t"].train_args == ["--es-flaws=blv", "--moe-flaw-teacher"] and by["14a"].train_args == []
    assert by["hard_t"].train_args == ["--es-flaws=blv", "--moe-flaw-routing=hard"]
    assert by["hard_t"].moe == {"flaw_routing": "hard"} and by["hard_t"].seeds == (0, 1, 2) and by["hard_t"].wave == 2
    assert by["hard_t"].mode == "clean" and by["hard_t"].extra == [] and by["hard_t"].classes == "all"
    assert by["unseen_d"].classes == by["unseen_t"].classes == "no_vizwiz" and by["blv_d"].classes == "all"
    assert by["unseen_d"].train_args == ["--es-flaws=blv", "--classes=no_vizwiz"]
    assert by["unseen_t"].train_args == ["--es-flaws=blv", "--classes=no_vizwiz", "--moe-flaw-teacher"]
    cfix = {k: by[k] for k in by if k.startswith("cfix_")}
    assert sorted(cfix) == ["cfix_all", "cfix_bal", "cfix_cap", "cfix_noise", "cfix_shared", "cfix_warm"]
    assert all(r.seeds == (0,) and r.wave == 2 and r.extra == by["20d"].extra and r.mode == "clean"
               for r in cfix.values())
    assert by["cfix_warm"].train_args == ["--moe-warmup-epochs=1"]
    assert by["cfix_shared"].train_args == ["--moe-shared-head"]
    assert by["cfix_cap"].train_args == ["--moe-capacity=1.25"]
    assert by["cfix_all"].moe == {"warmup_epochs": 1, "shared_head": True, "balance_weight": 0.5,
                                  "importance_weight": 0.5}
    assert by["unseen_t"].seeds == (0, 1, 2) and by["unseen_t"].wave == 2 and by["unseen_d"].mode == "clean"
    assert by["vizqa_a"].train_args == by["vizqa_c"].train_args == ["--train-data=vizqa"]
    assert by["vizqa_c"].model == "mobilenet_v3" and by["vizqa_a"].mode == "clean" and by["vizqa_a"].extra == []
    assert by["vizqa_a"].train_data == "vizqa" and by["14a"].train_data == "tiny+es" and by["vizqa_a"].wave == 2


def test_table_plan_lines_and_overview():
    from baselines.table import overview, plan_lines

    lines = plan_lines()
    assert "set tiny_hand_damaged synthetic/systematic_mixed/index_train.csv made_by_plan" in lines
    assert "row 6a resnet50 mixed gan1_es_manual,gan1_es_auto,gan2_vizwiz geometric 0,1,2 1 -" in lines
    assert "row 13c mobilenet_v3 augmix - none 0,1,2 1 - optional" in lines and "pretrained 1b resnet152" in lines
    assert "row 14a resnet50 clean - none 0,1,2 2 -" in lines and "row 14d moe clean - none 0,1,2 2 -" in lines
    assert "row tune1 moe clean tiny_hand_damaged none 0 2 --moe-balance-weight=0.001" in lines
    assert "last resnet152" in lines
    assert "row 18b resnet152 clean diff_es_manual,diff_es_auto,diff_vizwiz geometric 0,1,2 2 - optional" in lines
    assert "row 4d moe mixed diff_es_manual,diff_es_auto,diff_vizwiz none 0,1,2 1 -" in lines
    assert "row 9b moe @pick @pick:2d+3d+4d @pick 0,1,2 3 --moe-settings=dropout" in lines
    assert "row 8 moe @pick @pick:2d+3d+4d @pick 0,1,2 3 --moe-gates=fixed" in lines and "limit moe 2" in lines
    assert lines.index("limit resnet152 1") < lines.index("limit resnet50 2")
    text = overview()
    assert "Is it the generator, or just 90k more images?" in text and "compare with 3a, 4a" in text
    assert "gan2 (trained on tiny_train, vizwiz_pool, unconfirmed)" in text
    assert "(seeds 0, 1, 2, wave 2)" in text and "14c mobilenet_v3 · 14d moe  (seeds 0, 1, 2, wave 2)" in text
    assert "damage      none (clean) on Tiny" in text
    assert "MoE         gates fixed, settings none, flaw labels off" in text
    assert "the data of the best of 2d, 3d, 4d (by es_tune_auto" in text
    assert "row blv_t moe clean - none 0,1,2 2 --es-flaws=blv,--moe-flaw-teacher" in lines
    assert "blv on the ES training photos" in text and "flaw teacher on" in text
    assert "row hard_t moe clean - none 0,1,2 2 --es-flaws=blv,--moe-flaw-routing=hard" in lines
    assert "hard flaw routing" in text
    assert "row unseen_t moe clean - none 0,1,2 2 --es-flaws=blv,--classes=no_vizwiz,--moe-flaw-teacher" in lines
    assert "classes     the 145 VizWiz doesn't have" in text and "compare with blv_d, blv_t" in text
    assert "row vizqa_a resnet50 clean - none 0,1,2 2 --train-data=vizqa" in lines
    assert "none: the VizWiz photos' own flaws only; no Tiny, no ES" in text


@pytest.mark.parametrize("change, error", [
    (lambda t: t["experiments"][2].update(trains_on=["tiny_train", "es_train_scenes", "gan9"]), "unknown name 'gan9'"),
    (lambda t: t["experiments"][1].update(trains_on=["tiny_train"]), "must train on es_train_scenes"),
    (lambda t: t["experiments"][1].update(damage=["augmix", "ours"]), "isn't one the trainer has"),
    (lambda t: t["experiments"][1].update(extra_damage=["blur"]), "unknown damage 'blur'"),
    (lambda t: t["generators"]["gan1"]["trained_on"].update(data=["imagenet"]), "unknown name 'imagenet'"),
    (lambda t: t["data"]["gan2_vizwiz"].update(generator="gan3"), "unknown name 'gan3'"),
    (lambda t: t["experiments"][1].update(seeds=[0, 0]), "seeds must be distinct"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "resnet50", "seeds": [1, 1]}}),
     "seeds must be distinct"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"gates": "soft"}}}),
     "moe option gates"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "resnet50", "moe": {"settings": "none"}}}),
     "need model: moe"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"gates": "fixed",
                                                                                  "flaw_labels": True}}}),
     "fixed gates have no router"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == 8).update(data_from={"best_of": ["2d", "3x"]}),
     "data_from row '3x'"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == 8).update(wave=1), "must be in a later wave"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == 8).update(trains_on=["tiny_train"]), "so no trains_on"),
    (lambda t: t["first"]["runs"].update({"2z": [0]}), "first: '2z' isn't a trained run"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"flaw_teacher": True}}}),
     "flaw_teacher needs the router and es_damage"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"flaw_routing": "hard"}}}),
     "flaw_routing hard needs the router and es_damage"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == "hard")["runs"].update(
        {"hard_x": {"model": "moe", "moe": {"flaw_routing": "hard", "flaw_teacher": True}}}),
     "flaw_routing hard needs the router and es_damage"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"flaw_routing": "soft"}}}),
     "moe option flaw_routing"),
    (lambda t: t["experiments"][1].update(es_damage=["ours"]), "ES damage \\['ours'\\] isn't one"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"warmup_epochs": 5}}}),
     "warmup_epochs must be a whole number below 5"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"warmup_epochs": 1.5}}}),
     "warmup_epochs must be a whole number"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"capacity": 0.5}}}),
     "capacity must be 0 \\(off\\) or >= 1"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"gates": "fixed",
                                                                                  "shared_head": True}}}),
     "fixed gates have no router to warm up"),
    (lambda t: t["experiments"][1]["runs"].update({"2e": {"model": "moe", "moe": {"shared_head": "yes"}}}),
     "moe option shared_head"),
    (lambda t: t["first"]["runs"].update({"tune1": [1]}), "has no seed 1"),
    (lambda t: t["experiments"][1].update(classes="cats"), "classes must be one of"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == "vizqa").update(
        trains_on=["tiny_train", "es_train_scenes", "vizwiz_qa"]), "vizwiz_qa is trained on alone"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == "vizqa").update(damage=["ours"]),
     "vizwiz_qa is trained on alone"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == "vizqa")["runs"].update(vizqa_d="moe"),
     "by a plain model"),
    (lambda t: next(e for e in t["experiments"] if e["id"] == 8).update(classes="no_vizwiz"),
     "data_from takes its data from the picked row, so no classes"),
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
    assert state["limits"] == "resnet152:1,resnet50:2,moe:2,mobilenet_v3:4,resnet50_film:2"
    assert state["apart"] == "resnet152+resnet50,resnet152+moe,resnet152+resnet50_film"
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
    assert ("14a", 1) in get and ("tune1", 0) in get and ("tune1", 1) not in get   # a run only has its own seeds

    text = progress.render(all_runs, state, color=False, now=now, width=120)
    assert "plan running · up to 2 at a time · now 1 resnet50" in text and "ETA ~" in text
    assert "✓ 53.4" in text and "ep 3/5" in text and "✗ failed" in text and "waiting for sets" in text
    assert "diff_es_pc150_p0" in text.split("Waiting for these sets")[1] and "train_11_s0" in text
    assert "\033[" not in text and "\033[" in progress.render(all_runs, state, color=True, now=now)
    row14 = next(line for line in text.splitlines() if line.startswith("14a "))
    assert row14.count("queued") == 3
    row14d = next(line for line in text.splitlines() if line.startswith("14d "))
    assert row14d.count("queued") == 3                          # 14d: 3 seeds, as the baselines (2026-12-09)

    # a plan with ONLY: the runs it leaves out say so (done ones stay done), and the ETA counts only its own
    (logs / "plan_state").write_text(f"pid={os.getpid()}\njobs=2\nsteps=train,manual\nonly=2a_s1,3a_s0\n")
    only_runs, only_state = progress.collect_runs(runs=runs, data=data, now=now)
    got = {(r.row.row, r.seed): r for r in only_runs}
    assert got["2a", 0].state == "done" and got["2a", 1].state == "running" and got["3a", 0].state == "queued"
    assert got["2a", 2].state == "skipped" and got["14d", 1].state == "skipped" and got["4a", 0].state == "skipped"
    assert got["11", 0].state == "skipped" and got["2a", 2].left == 0
    only_text = progress.render(only_runs, only_state, color=False, now=now, width=120)
    assert "ONLY=2a_s1,3a_s0" in only_text and "not in this run" in only_text
    assert next(line for line in only_text.splitlines() if line.startswith("14d ")).count("not in this run") == 3
    assert progress.eta_seconds(only_runs, 2, {}, []) < progress.eta_seconds(all_runs, 2, {}, [])

    (logs / "plan_state").write_text("pid=999999999\njobs=2\nsteps=train,manual\n")   # the plan has stopped
    stopped = {(r.row.row, r.seed): r for r in progress.collect_runs(runs=runs, data=data, now=now)[0]}
    assert stopped["2a", 1].state == "queued"
    assert "plan not running" in progress.render(*progress.collect_runs(runs=runs, data=data, now=now), now=now)


# ---------------------------------------------------------------- the MoE (EXPERIMENT_CHOICES.md 13)
NAN = float("nan")


def moe_info(n=6):
    """A batch's info: settings known for images 0, 2, 4 (camera sim, ES manual, camera sim)."""
    info = {"iso": [200, NAN, 800, NAN, 3200, NAN], "shutter": [0.01, NAN, 0.05, NAN, 0.4, NAN],
            "aperture": [5.0, NAN, 8.0, NAN, 13.0, NAN], "has_settings": [1, 0, 1, 0, 1, 0],
            "flaw": ["camera", "dark", "es_manual", "clean", "camera", "framing"],
            "source": ["tiny", "tiny", "es", "extra", "tiny", "tiny"]}
    return {k: v[:n] for k, v in info.items()}


def test_moe_model_routes_each_image_to_two_experts():
    import torch

    from baselines.models import build_model, count_parameters

    torch.manual_seed(0)
    m = build_model("moe", pretrained=False).eval()
    assert 69e6 < count_parameters(m) < 72e6                    # trunk + 4 layer4s + heads, router, settings MLP
    x = torch.randn(5, 3, 64, 64)
    out = m.forward_full(x)
    assert out["logits"].shape == (5, 200) and torch.equal(m(x), out["logits"])
    assert ((out["weights"] > 0).sum(1) == 2).all() and torch.allclose(out["weights"].sum(1), torch.ones(5))
    assert torch.allclose(out["probs"].sum(1), torch.ones(5))
    # the blend is the weighted sum of the two chosen experts' logits
    h = m.trunk(x)
    by_hand = sum(out["weights"][:, k, None] * e(h) for k, e in enumerate(m.experts))
    assert torch.allclose(by_hand, out["logits"], atol=1e-5)

    fixed = build_model("moe", pretrained=False, gates="fixed").eval()
    f = fixed.forward_full(x)
    assert torch.allclose(f["weights"], torch.full((5, 4), 0.25))
    assert torch.allclose(f["logits"], torch.stack([e(fixed.trunk(x)) for e in fixed.experts], 1).mean(1), atol=1e-5)
    with pytest.raises(ValueError, match="takes no MoE options"):
        build_model("resnet50", pretrained=False, gates="fixed")


def test_moe_settings_embedding_and_nudge():
    import torch

    from baselines.moe import MoE, settings_from_info

    m = MoE(pretrained=False)
    s, has = settings_from_info(moe_info())
    assert has.tolist() == [1, 0, 1, 0, 1, 0]
    e = m.embed(s, has)
    for i in (1, 3, 5):                                           # f = 0: exactly the missing vector m
        assert torch.equal(e[i], m.missing.detach()) or torch.allclose(e[i], m.missing)
    assert not torch.allclose(e[0], m.missing)
    # f = 0 ignores whatever the settings say, NaN included
    other = torch.tensor([[12800.0, 0.4, 20.0]] * 6)
    assert torch.allclose(m.embed(other, torch.zeros(6)), m.embed(s, torch.zeros(6)))
    assert torch.isfinite(m.embed(torch.full((6, 3), NAN), torch.ones(6))).all()
    assert torch.allclose(m.embed(s, has)[1], m.missing)

    plain, same = MoE(pretrained=False, nudge=0), MoE(pretrained=False, nudge=0.01, seed=3)
    w = [e.layer4[0].conv1.weight for e in plain.experts]
    assert all(torch.equal(w[0], x) for x in w)                   # without the nudge: identical copies
    v = [e.layer4[0].conv1.weight for e in same.experts]
    assert not torch.equal(v[0], v[1])
    torch.manual_seed(7)                                          # random base weights (no ImageNet) need a seed
    a = MoE(pretrained=False, nudge=0.01, seed=3).experts[1].layer4[0].conv1.weight
    torch.manual_seed(7)
    assert torch.equal(a, MoE(pretrained=False, nudge=0.01, seed=3).experts[1].layer4[0].conv1.weight)   # repeatable


def test_moe_loss_variants():
    import torch
    import torch.nn as nn

    from baselines.moe import MoE, flaw_targets, moe_loss

    torch.manual_seed(0)
    m, ce = MoE(pretrained=False), nn.CrossEntropyLoss()
    x, y, info = torch.randn(6, 3, 64, 64), torch.randint(0, 200, (6,)), moe_info()
    loss, out, parts = moe_loss(m, x, y, info, ce)
    assert set(parts) == {"ce", "teacher_ce", "kl_logits", "kl_gates", "balance"}
    loss.backward()
    assert m.settings_mlp[0].weight.grad.abs().sum() > 0          # the teacher pass trains the settings MLP
    assert m.missing.grad.abs().sum() > 0                         # the student trains m
    for kw, terms in [({"settings": "dropout"}, {"ce", "balance"}), ({"settings": "none"}, {"ce", "balance"}),
                      ({"flaw_labels": True}, {"ce", "teacher_ce", "kl_logits", "kl_gates", "balance", "flaw"})]:
        assert set(moe_loss(m, x, y, info, ce, **kw)[2]) == terms
    none = moe_info()
    none["has_settings"] = [0] * 6                                # no photo with settings: no teacher pass
    assert set(moe_loss(m, x, y, none, ce)[2]) == {"ce", "balance"}
    assert set(moe_loss(MoE(pretrained=False, gates="fixed"), x, y, info, ce)[2]) == {"ce"}
    # 9c's hand labels: Tiny's named flaws only (clean / dark / framing), not ES, camera or synthetic images
    assert flaw_targets(info).tolist() == [-1, 1, -1, -1, -1, 3]


RATES = {"framing": 0.525, "blur": 0.354, "rotation": 0.156, "obscured": 0.024}


def test_es_blv_flaws_rates_rolls_and_names():
    from PIL import Image

    from baselines.es_flaws import blv_flaws, count_rates, load_rates, roll_flaws

    rows = [{"flags": f} for f in ("BLR|FRM", "FRM", "none", "ROT|OBS|FRM", "unknown")]
    assert count_rates(rows) == ({"framing": 0.75, "blur": 0.25, "rotation": 0.25, "obscured": 0.25}, 4)
    rng = np.random.default_rng(0)
    rolls = [roll_flaws(rng, RATES) for _ in range(20000)]
    for f, r in RATES.items():                                    # each flaw at its own rate, independently
        assert abs(np.mean([f in x for x in rolls]) - r) < 0.015
    expect_clean = np.prod([1 - r for r in RATES.values()])
    assert abs(np.mean([not x for x in rolls]) - expect_clean) < 0.015
    assert np.mean([len(x) >= 2 for x in rolls]) > 0.2            # several flaws on some photos
    im = Image.new("RGB", (64, 64), (120, 80, 40))
    assert blv_flaws(im, rng, dict.fromkeys(RATES, 0.0)) == (im, "clean")
    out, name = blv_flaws(im, rng, dict.fromkeys(RATES, 1.0))
    assert name == "blur+framing+obscured+rotation" and out.size == im.size
    with pytest.raises(SystemExit, match="count the rates first"):
        load_rates("/no/such/rates.json")


def test_film_model_starts_as_resnet50_and_trains_like_the_moe():
    """ResNet-50 + FiLM: gamma = beta = 0 at the start (plain ResNet-50); kl: teacher + student + KL on photos with
    settings, student only without; dropout: one pass; the settings change the output once FiLM has learnt."""
    import torch
    import torch.nn.functional as F

    from baselines.film import film_loss
    from baselines.models import SETTINGS_MODELS, build_model

    torch.manual_seed(0)
    m = build_model("resnet50_film", pretrained=False, seed=0).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        plain = m.fc(torch.flatten(F.adaptive_avg_pool2d(m.layer4(m.trunk(x)), 1), 1))
        assert torch.allclose(m(x), plain)
    assert "resnet50_film" in SETTINGS_MODELS and any(q is m.missing for q in m.new_parameters())
    ce, labels = torch.nn.CrossEntropyLoss(), torch.tensor([1, 2])
    m.train()
    loss, out, parts = film_loss(m, x, labels, moe_info(2), ce)
    assert set(parts) == {"ce", "teacher_ce", "kl_logits"} and out["logits"].shape == (2, 200)
    loss.backward()
    assert m.film3.weight.grad.abs().sum() > 0 and m.film4.weight.grad.abs().sum() > 0
    none = dict(moe_info(2), has_settings=[0, 0])
    assert set(film_loss(m, x, labels, none, ce)[2]) == {"ce"}               # no settings: the student alone
    assert set(film_loss(m, x, labels, moe_info(2), ce, settings="dropout")[2]) == {"ce"}
    with torch.no_grad():
        m.film4.weight.normal_()
        m.eval()
        s = torch.tensor([[100.0, 0.01, 4.0]] * 2)
        assert not torch.allclose(m.forward_full(x, s, torch.ones(2))["logits"], m(x))   # settings read: f = 1


def test_film_train_test_and_collect(root):
    from baselines import collect, test, train

    common = ["--epochs", "1", "--batch-size", "4", "--img-size", "64", "--workers", "0", "--device", "cpu",
              "--no-pretrained", "--es-limit", "12", "--per-class", "8", "--model", "resnet50_film", "--mode", "mixed"]
    train.main([*common, "--experiment", "film_a", "--seed", "0"])
    with pytest.raises(SystemExit):
        train.main(["--model", "resnet50", "--film-settings", "dropout", "--device", "cpu"])
    runs = root / "runs/baselines"
    hist = json.loads((runs / "expfilm_a_resnet50_film_s0/history.json").read_text())
    assert {"ce", "teacher_ce", "kl_logits"} <= set(hist[0]["loss_terms"]) and "routing" not in hist[0]
    best = str(runs / "expfilm_a_resnet50_film_s0/best.pt")
    kw = ["--img-size", "64", "--workers", "0", "--device", "cpu"]
    test.main(["--checkpoint", best, "--tests", "es_test_auto,vizwiz", *kw])
    test.main(["--checkpoint", best, "--tests", "es_test_manual_settings", "--tag", "manual_settings", *kw])
    upper = json.loads((runs / "expfilm_a_resnet50_film_s0/test_summary_manual_settings.json").read_text())
    assert "upper bound" in upper["es_test_manual_settings"]["note"]
    collect.main([])
    table = pd.read_csv(runs / "baseline_results.csv")
    assert ["film_a", "resnet50 + FiLM"] in table[["Experiment", "Model"]].values.tolist()


def test_flaw_teacher_targets_and_loss():
    import torch
    import torch.nn as nn

    from baselines.es_flaws import teacher_targets
    from baselines.moe import MoE, RoutingStats, moe_loss

    info = moe_info()
    info["flaw"] = ["clean", "blur+framing", "obscured+rotation", "framing+obscured+rotation", "clean", "es_auto"]
    info["source"] = ["es", "es", "es", "es", "tiny", "es"]
    info["capture"] = ["manual", "auto", "manual", "auto", "", "auto"]
    t, named = teacher_targets(info)
    assert named.tolist() == [True, True, True, True, False, False]     # Tiny and undamaged ES photos: no target
    assert t[:4].tolist() == [[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1], [0, 0, 0.5, 0.5]]

    torch.manual_seed(0)
    m, ce = MoE(pretrained=False), nn.CrossEntropyLoss()
    x, y = torch.randn(6, 3, 64, 64), torch.randint(0, 200, (6,))
    loss, out, parts = moe_loss(m, x, y, info, ce, flaw_teacher=True)
    assert "flaw_teacher" in parts and "flaw" not in parts
    p = out["probs"][:4].detach()
    expect = -(t[:4] * torch.log(p)).sum(1).mean()
    assert abs(parts["flaw_teacher"] - expect.item()) < 1e-4
    loss.backward()
    assert m.router[0].weight.grad.abs().sum() > 0
    assert "flaw_teacher" not in moe_loss(m, x, y, info, ce)[2]

    stats = RoutingStats()
    stats.add(out, info)
    s = stats.summary()
    assert {"es:clean", "es:blur+framing", "clean", "es_auto"} <= set(s["top1_by_group"])
    assert set(s["es_top1_by_flaw"]) == {"clean", "blur", "framing", "obscured", "rotation"}
    assert set(s["es_top1_by_capture"]) == {"es_manual", "es_auto"} and 0 <= s["teacher_hit"] <= 1
    assert "teacher_hit" not in RoutingStats().summary()


def test_hard_flaw_routing():
    import torch
    import torch.nn as nn

    from baselines.es_flaws import teacher_targets
    from baselines.moe import HARD_ROUTE_WEIGHT, MoE, balance_loss, moe_loss

    info = moe_info()
    # rows 0 / 2 / 4 have settings (so the teacher pass runs on them too); ES rows 0-3 have targets, 4-5 don't
    info["flaw"] = ["blur", "blur+framing", "obscured+rotation", "framing+obscured+rotation", "clean", "es_auto"]
    info["source"] = ["es", "es", "es", "es", "tiny", "es"]
    t, forced = teacher_targets(info)
    assert forced.tolist() == [True, True, True, True, False, False]

    torch.manual_seed(0)
    m, ce = MoE(pretrained=False), nn.CrossEntropyLoss()
    x, y = torch.randn(6, 3, 64, 64), torch.randint(0, 200, (6,))
    loss, out, parts = moe_loss(m, x, y, info, ce, flaw_routing="hard")
    w = out["weights"].detach()
    # labelled ES photos: exactly their flaws' experts, the router overridden (1 expert, 1/2 + 1/2, 1/2 + 1/2 on e2-e3)
    assert torch.allclose(w[:4], t[:4])
    assert w[0].tolist() == [0, 1, 0, 0] and w[1].tolist() == [0, 0.5, 0.5, 0] and w[2].tolist() == [0, 0, 0, 1]
    # the others: the router's own top 2
    p = out["probs"].detach()
    for i in (4, 5):
        assert set(w[i].nonzero().squeeze(1).tolist()) == set(p[i].topk(2).indices.tolist())
    assert "hard_route" in parts and "flaw_teacher" not in parts and "teacher_ce" in parts
    expect = -(t[:4] * torch.log(p[:4])).sum(1).mean()
    assert abs(parts["hard_route"] - expect.item()) < 1e-4 and HARD_ROUTE_WEIGHT == 1.0
    assert abs(parts["balance"] - balance_loss(p[4:], w[4:]).item()) < 1e-5   # only the photos the router routes
    loss.backward()
    assert m.router[0].weight.grad.abs().sum() > 0
    assert m.experts[1].fc.weight.grad.abs().sum() > 0        # e1 trained on its forced blur photos

    # every photo forced: no balancing term to fight the labels; default runs: no hard_route
    info2 = {**info, "flaw": ["clean"] * 6, "source": ["es"] * 6}
    assert moe_loss(m, x, y, info2, ce, flaw_routing="hard")[2]["balance"] == 0
    assert "hard_route" not in moe_loss(m, x, y, info, ce)[2]
    # head(force=): rows of zeros fall back to the router
    force = torch.zeros(6, 4)
    force[0, 3] = 1
    with torch.no_grad():
        o = m.forward_full(x)
        f = m.head(m.trunk(x), force=force)
    assert f["weights"][0].tolist() == [0, 0, 0, 1] and torch.equal(f["weights"][1:], o["weights"][1:])
    with pytest.raises(AssertionError):
        moe_loss(m, x, y, info, ce, flaw_routing="soft")


def test_collapse_fixes():
    import torch
    import torch.nn as nn

    from baselines.moe import (MoE, N_EXPERTS, TOP_K, capacity_slots, capacity_top_k, grad_norms, importance_loss,
                               moe_loss)

    # importance: 0 when the weight is even, (N - 1) when one expert takes it all
    assert importance_loss(torch.full((8, 4), 0.25)).item() == 0
    assert abs(importance_loss(torch.eye(4)[[0] * 8]).item() - (N_EXPERTS - 1)) < 1e-6

    # capacity: every photo still gets exactly 2 experts, none over the cap, even when the router wants only e0
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(128, 4) + torch.tensor([6.0, 3.0, 0, 0]), 1)
    for c in (1.25, 2.0):
        chosen = capacity_top_k(probs, c)
        assert (chosen.sum(1) == TOP_K).all() and (chosen.sum(0) <= capacity_slots(128, c)).all()
    tight = capacity_top_k(probs, 1.0)   # no slack: a photo can be left only room it holds, then goes over the cap
    assert (tight.sum(1) == TOP_K).all() and (tight.sum(0) <= capacity_slots(128, 1.0) + 4).all()
    assert capacity_slots(128, 1.25) == 80 and capacity_slots(1, 1.0) == TOP_K
    assert torch.equal(capacity_top_k(probs, 100.0), torch.zeros_like(probs, dtype=torch.bool).scatter(
        1, probs.topk(TOP_K, 1).indices, True))                       # no cap in reach: the plain top 2
    one = capacity_top_k(torch.tensor([[0.7, 0.2, 0.06, 0.04]] * 4), 1.0)   # cap 2: e0 / e1 to the 2 first only
    assert one.sum(0).tolist() == [2, 2, 2, 2]

    # shared head: one module, counted once by the optimiser, fewer parameters; expert(h) still answers alone
    m, plain = MoE(pretrained=False, shared_head=True), MoE(pretrained=False)
    assert len({id(e.fc) for e in m.experts}) == 1
    assert len({id(q) for q in m.new_parameters()}) == len(m.new_parameters())
    n = sum(q.numel() for q in plain.parameters()) - sum(q.numel() for q in m.parameters())
    assert n == 3 * (2048 * 200 + 200)
    MoE(pretrained=False, shared_head=True).load_state_dict(m.state_dict())   # checkpoints rebuild

    ce, info = nn.CrossEntropyLoss(), moe_info()
    x, y = torch.randn(6, 3, 64, 64), torch.randint(0, 200, (6,))
    # warm-up (dense): every expert at 1/4 and trained, the router untouched, nothing but CE
    loss, out, parts = moe_loss(m, x, y, info, ce, dense=True)
    loss.backward()
    g = grad_norms(m)
    assert set(parts) == {"ce"} and (out["weights"] == 0.25).all() and (g[:N_EXPERTS] > 0).all() and g[-1] == 0
    m.zero_grad()
    # importance on top of balance; noise moves the routing in training only (eval: f = 0, no noise)
    loss, out, parts = moe_loss(m, x, y, info, ce, importance_weight=0.5)
    assert "importance" in parts and "balance" in parts
    assert "importance" not in moe_loss(m, x, y, info, ce)[2]
    gen = torch.Generator().manual_seed(1)
    _, noisy, _ = moe_loss(m, x, y, info, ce, router_noise=5.0, generator=gen)
    assert not torch.allclose(noisy["probs"], out["probs"])
    _, capped, _ = moe_loss(m, x, y, info, ce, capacity=1.0)
    assert ((capped["weights"] > 0).sum(1) == TOP_K).all() and torch.allclose(capped["weights"].sum(1), torch.ones(6))
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_train_with_blv_flaws_on_es(root, tmp_path):
    import torch

    from baselines import collect, train
    from baselines.data import ESIndexed, es_rows

    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"rates": RATES}))
    always = tmp_path / "always.json"
    always.write_text(json.dumps({"rates": dict.fromkeys(RATES, 1.0)}))
    ds = ESIndexed(es_rows("train"), flaw_rates=json.loads(always.read_text())["rates"])
    _, _, info = ds[0]
    assert info["flaw"] == "blur+framing+obscured+rotation" and info["source"] == "es"
    manual = es_rows("train", "manual")
    _, _, mi = ESIndexed(manual, flaw_rates=dict.fromkeys(RATES, 1.0))[0]
    assert mi["has_settings"] == 1 and mi["iso"] > 0                      # real camera settings kept
    assert ESIndexed(es_rows("tune"))[0][2]["flaw"].startswith("es_")    # tune / test: never damaged

    common = ["--epochs", "1", "--batch-size", "4", "--img-size", "64", "--workers", "0", "--device", "cpu",
              "--no-pretrained", "--es-limit", "12", "--per-class", "8", "--mode", "clean", "--es-flaws", "blv",
              "--es-flaw-rates", str(rates), "--seed", "0"]
    train.main([*common, "--experiment", "blv_t", "--model", "moe", "--moe-flaw-teacher"])
    train.main([*common, "--experiment", "blv_a", "--model", "resnet50"])
    train.main([*common, "--experiment", "hard_t", "--model", "moe", "--moe-flaw-routing", "hard"])
    runs = root / "runs/baselines"
    hist = json.loads((runs / "expblv_t_moe_s0/history.json").read_text())
    r = hist[0]["routing"]
    assert "flaw_teacher" in hist[0]["loss_terms"] and 0 <= r["teacher_hit"] <= 1
    assert any(g.startswith("es:") for g in r["top1_by_group"]) and r["es_top1_by_flaw"]
    cfg = json.loads((runs / "expblv_t_moe_s0/config.json").read_text())
    assert cfg["es_flaws"] == "blv" and cfg["es_flaw_rates_used"] == RATES and cfg["moe_flaw_teacher"]
    for bad in (["--moe-flaw-teacher"], ["--es-flaws", "blv", "--train-data", "tiny"],
                ["--es-flaws", "blv", "--moe-flaw-teacher", "--moe-flaw-labels"],
                ["--moe-flaw-routing", "hard"],
                ["--es-flaws", "blv", "--moe-flaw-routing", "hard", "--moe-flaw-teacher"],
                ["--es-flaws", "blv", "--moe-flaw-routing", "hard", "--moe-flaw-labels"],
                ["--es-flaws", "blv", "--moe-flaw-routing", "hard", "--moe-gates", "fixed"]):
        with pytest.raises(SystemExit):
            train.main(["--model", "moe", "--device", "cpu", "--es-flaw-rates", str(rates), *bad])
    with pytest.raises(SystemExit):
        train.main(["--model", "resnet50", "--device", "cpu", "--moe-flaw-routing", "hard"])

    # row cfix: warm-up for the first epoch (never best.pt), then the router with everything else on
    common2 = [c for c in common if c not in ("--es-flaws", "blv", "--es-flaw-rates", str(rates))]
    common2[common2.index("--epochs") + 1] = "2"
    train.main([*common2, "--experiment", "cfix_all", "--model", "moe", "--moe-warmup-epochs", "1",
                "--moe-shared-head", "--moe-balance-weight", "0.5", "--moe-importance-weight", "0.5",
                "--moe-router-noise", "1.0", "--moe-capacity", "1.25"])
    fix = json.loads((runs / "expcfix_all_moe_s0/history.json").read_text())
    assert fix[0]["warmup"] and "warmup" not in fix[1] and set(fix[0]["loss_terms"]) == {"ce"}
    assert "importance" in fix[1]["loss_terms"]
    assert json.loads((runs / "expcfix_all_moe_s0/summary.json").read_text())["best_epoch"] == 2
    ck = torch.load(runs / "expcfix_all_moe_s0/best.pt", map_location="cpu")
    assert ck["model_kwargs"]["shared_head"] is True
    for bad in (["--moe-warmup-epochs", "5"], ["--moe-capacity", "0.5"], ["--moe-router-noise", "-1"],
                ["--moe-gates", "fixed", "--moe-shared-head"]):
        with pytest.raises(SystemExit):
            train.main(["--model", "moe", "--device", "cpu", *bad])
    with pytest.raises(SystemExit):
        train.main(["--model", "resnet50", "--device", "cpu", "--moe-shared-head"])
    hard = json.loads((runs / "exphard_t_moe_s0/history.json").read_text())
    assert "hard_route" in hard[0]["loss_terms"] and "flaw_teacher" not in hard[0]["loss_terms"]
    assert 0 <= hard[0]["routing"]["teacher_hit"] <= 1
    assert json.loads((runs / "exphard_t_moe_s0/config.json").read_text())["moe_flaw_routing"] == "hard"

    collect.main([])
    table = pd.read_csv(runs / "baseline_results.csv")
    assert ["moe (+ flaw teacher)", "tiny+es (manual + auto, BLV flaws)"] in \
        table[["Model", "Training data"]].values.tolist()
    assert ["hard_t", "moe (hard flaw routing)"] in table[["Experiment", "Model"]].values.tolist()
    assert ["cfix_all", "moe (balance 0.5, warm-up 1, shared head, importance 0.5, router noise 1.0, capacity 1.25)"] \
        in table[["Experiment", "Model"]].values.tolist()


def hold_out_one_class(monkeypatch, modules):
    """The fake VizWiz shares all 3 fake classes with Tiny; pretend it shares only the first (WNIDS[0]), so
    --classes no_vizwiz keeps the other 199. modules: where vizwiz_rows is looked up. Returns the held class."""
    from baselines import data

    held, real = LABEL[WNIDS[0]], data.vizwiz_rows
    fake = lambda index=None: (real(index)[0], [held])   # noqa: E731
    for m in modules:
        monkeypatch.setattr(m, "vizwiz_rows", fake)
    return held


def test_train_and_test_without_the_vizwiz_classes(root, tmp_path, monkeypatch, capsys):
    """Row unseen: --classes no_vizwiz leaves the VizWiz classes out of training, held-out and ES-tune, and guesses
    only the others; baselines.test scores ES on those only and refuses the VizWiz tests."""
    from baselines import collect, data, test, train
    from baselines.data import class_subset, es_rows, tiny_from_index

    held = hold_out_one_class(monkeypatch, [data])
    assert class_subset("all") is None and len(class_subset("no_vizwiz")) == 199 and held not in \
        class_subset("no_vizwiz")
    with pytest.raises(ValueError):
        class_subset("cats")
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"rates": RATES}))
    train.main(["--epochs", "1", "--batch-size", "4", "--img-size", "64", "--workers", "0", "--device", "cpu",
                "--no-pretrained", "--per-class", "8", "--mode", "clean", "--es-flaws", "blv",
                "--es-flaw-rates", str(rates), "--seed", "0", "--experiment", "unseen_d", "--model", "moe",
                "--classes", "no_vizwiz"])
    assert "Classes: the 199 VizWiz doesn't have" in capsys.readouterr().out
    run = root / "runs/baselines/expunseen_d_moe_s0"
    assert json.loads((run / "config.json").read_text())["classes"] == "no_vizwiz"
    tune = es_rows("tune")
    assert json.loads((run / "summary.json").read_text())["es_tune_full_n"] == int((tune.label != held).sum())
    _, hold = tiny_from_index()
    assert any(lab == held for _, lab in hold)                     # the fake data has the held class ...

    test.main(["--checkpoint", str(run / "best.pt"), "--tests", "es_test_auto", "--device", "cpu", "--workers", "0",
               "--img-size", "64"])
    t = json.loads((run / "test_summary.json").read_text())["es_test_auto"]
    auto = es_rows("test", "auto")
    assert t["n_images"] == int((auto.label != held).sum()) < len(auto)   # ... and it's left out of ES-test
    assert t["n_classes"] == 199 and t["classes"] == "no_vizwiz"
    pred = pd.read_csv(run / "test_predictions.csv")
    assert held not in set(pred.prediction) and held not in set(pred.label)
    for bad in ("vizwiz", "es_test_auto,vizwiz_200", "vizwiz200"):
        with pytest.raises(SystemExit, match="trained without the 55 VizWiz classes"):
            test.main(["--checkpoint", str(run / "best.pt"), "--tests", bad, "--device", "cpu", "--workers", "0",
                       "--img-size", "64", "--tag", "x"])

    collect.main([])
    table = pd.read_csv(root / "runs/baselines/baseline_results.csv")
    assert "tiny+es (manual + auto, BLV flaws, 145 classes: no VizWiz class)" in set(table["Training data"])


def test_vizwiz_qa_labels_and_training_on_them(root, monkeypatch):
    """Row vizqa: the teacher keeps a pool photo when its top-1 is a Tiny class with p >= 0.5; the kept photos are a
    valid index (labels match their wnids) that baselines.train --train-data vizqa trains on alone; a test photo in
    them is refused by baselines.test."""
    from baselines import collect, test, train, vizwiz_qa
    from baselines.classes import TINY_IN_1K
    from baselines.data import read_index, vizqa_from_index

    names = [f"VizWiz_train_{k:08d}.jpg" for k in range(100, 106)]
    for k, n in enumerate(names):
        img(root / "vizwiz/images/train" / n, 300 + k)
    rows = [{"path": f"vizwiz/images/train/{n}", "role": "tune" if k == 5 else "train"} for k, n in enumerate(names)]
    monkeypatch.setattr(vizwiz_qa, "pool", lambda workers, config=None: rows)
    t0, t1 = LABEL[WNIDS[0]], LABEL[WNIDS[1]]
    not_tiny = next(k for k in range(1000) if k not in TINY_IN_1K)
    answers = ([TINY_IN_1K[t0], TINY_IN_1K[t1], not_tiny, TINY_IN_1K[t0], TINY_IN_1K[t1], TINY_IN_1K[t0]],
               [0.9, 0.6, 0.95, 0.49, 0.5, 0.8])   # kept: 0, 1, 4 (p 0.5 counts), 5 (tune); not 2 (not Tiny), 3
    monkeypatch.setattr(vizwiz_qa, "top1", lambda *a, **k: answers)
    assert vizwiz_qa.main(["--no-download", "--device", "cpu", "--workers", "0"]) == 0
    index = root / "baselines/index"
    every, kept = pd.read_csv(index / "vizwiz_qa_all.csv"), read_index("vizwiz_qa")   # read_index checks the wnids
    assert len(every) == 6 and every.kept.tolist() == [True, True, False, False, True, True]
    assert kept.label.tolist() == [t0, t1, t1, t0] and kept.role.tolist() == ["train"] * 3 + ["tune"]
    summary = json.loads((index / "vizwiz_qa.json").read_text())
    assert summary["kept"] == 4 and summary["pool"] == 6 and summary["threshold"] == 0.5 and summary["classes"] == 2
    tr, tu = vizqa_from_index()
    assert len(tr) == 3 and len(tu) == 1 and all(p.exists() for p, _ in tr)
    with pytest.raises(SystemExit):
        vizwiz_qa.main(["--threshold", "0"])

    common = ["--epochs", "1", "--batch-size", "2", "--img-size", "64", "--workers", "0", "--device", "cpu",
              "--no-pretrained", "--es-limit", "12", "--train-data", "vizqa", "--seed", "0"]
    train.main([*common, "--experiment", "vizqa_c", "--model", "mobilenet_v3", "--mode", "clean"])
    run = root / "runs/baselines/expvizqa_c_mobilenet_v3_s0"
    assert json.loads((run / "config.json").read_text())["train_data"] == "vizqa"
    assert json.loads((run / "history.json").read_text())[0]["es_tune_auto"] is not None   # best.pt: ES-tune, as ever
    for bad in (["--mode", "mixed", "--model", "resnet50"], ["--mode", "clean", "--model", "moe"]):
        with pytest.raises(SystemExit):
            train.main([*common, *bad])
    kw = ["--img-size", "64", "--workers", "0", "--device", "cpu"]
    test.main(["--checkpoint", str(run / "best.pt"), "--tests", "es_test_auto,vizwiz", *kw])
    assert "vizwiz" in json.loads((run / "test_summary.json").read_text())
    collect.main([])
    table = pd.read_csv(root / "runs/baselines/baseline_results.csv")
    assert "VizWiz QA only (teacher labels)" in set(table["Training data"])

    leak = read_index("vizwiz_test").name.iloc[0]                 # a test photo in the QA photos: refused
    qa = pd.read_csv(index / "vizwiz_qa.csv")
    qa.loc[0, "path"] = f"vizwiz/images/train/{leak}"
    qa.to_csv(index / "vizwiz_qa.csv", index=False)
    with pytest.raises(SystemExit, match="test photos found in vizwiz_qa.csv"):
        test.main(["--checkpoint", str(run / "best.pt"), "--tests", "vizwiz", *kw, "--tag", "x"])


def test_extra_sets_carry_their_camera_settings(root):
    from baselines.data import TinyAugmented, load_extra

    run = fake_gan_run(root)
    rows = [json.loads(line) for line in (run / "metadata.jsonl").read_text().splitlines()]
    for i, r in enumerate(rows):
        r["camera"] = ({"mode": "param_control", "light": "l1", "iso": 800, "shutter_s": 0.05, "aperture": 8.0}
                       if i % 2 else {"mode": "auto_exposure", "light": "l1", "iso": None, "shutter_s": None,
                                      "aperture": None})
    (run / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    [(_, items)] = load_extra(["synthetic/fake_gan"])
    known = [it for it in items if len(it) == 3]
    assert known and len(known) < len(items)                      # manual settings known, auto exposure not
    assert known[0][2] == {"iso": 800.0, "shutter": 0.05, "aperture": 8.0, "has_settings": 1}
    ds = TinyAugmented(items, "clean", source="extra")
    infos = [ds[i][2] for i in range(len(items))]
    assert {(i["has_settings"], i["iso"] == 800.0) for i in infos} == {(1, True), (0, False)}


def test_moe_train_test_and_collect(root):
    from baselines import collect, test, train

    common = ["--epochs", "1", "--batch-size", "4", "--img-size", "64", "--workers", "0", "--device", "cpu",
              "--no-pretrained", "--es-limit", "12", "--per-class", "8", "--model", "moe", "--mode", "mixed"]
    train.main([*common, "--experiment", "2d", "--seed", "0"])
    train.main([*common, "--experiment", "8", "--seed", "0", "--moe-gates", "fixed", "--data-from", "2d"])
    with pytest.raises(SystemExit):
        train.main(["--model", "resnet50", "--moe-settings", "none", "--device", "cpu"])
    runs = root / "runs/baselines"
    hist = json.loads((runs / "exp2d_moe_s0/history.json").read_text())
    assert {"kl_logits", "kl_gates", "teacher_ce", "balance"} <= set(hist[0]["loss_terms"])
    assert abs(sum(hist[0]["routing"]["expert_load"].values()) - 1) < 1e-3
    assert {"es_manual", "camera"} & set(hist[0]["routing"]["top1_by_group"])
    assert set(hist[0]["grad_norm"]) == {"e0", "e1", "e2", "e3", "router"}
    assert hist[0]["grad_norm"]["router"] > 0 and all(v >= 0 for v in hist[0]["grad_norm"].values())
    cfg = json.loads((runs / "exp8_moe_s0/config.json").read_text())
    assert cfg["moe_settings"] == "none" and cfg["data_from"] == "2d"

    kw = ["--img-size", "64", "--workers", "0", "--device", "cpu"]
    d2 = str(runs / "exp2d_moe_s0/best.pt")
    test.main(["--checkpoint", d2, "--tests", "es_test_auto,vizwiz", *kw])
    test.main(["--checkpoint", d2, "--tests", "es_test_manual", "--tag", "manual", *kw])
    test.main(["--checkpoint", d2, "--tests", "es_test_manual_settings", "--tag", "manual_settings", *kw])
    upper = json.loads((runs / "exp2d_moe_s0/test_summary_manual_settings.json").read_text())
    upper = upper["es_test_manual_settings"]
    assert upper["n_images"] == 6 and "upper bound" in upper["note"]
    with pytest.raises(SystemExit, match="reads camera settings"):    # fixed gates: no router to read them
        test.main(["--checkpoint", str(runs / "exp8_moe_s0/best.pt"), "--tests", "es_test_manual_settings", *kw])

    collect.main([])
    table = pd.read_csv(runs / "baseline_results.csv")
    assert table[["Experiment", "Model"]].values.tolist() == [["2d", "moe"], ["8", "moe (fixed gates)"]]
    col = "ES-test manual, with settings % (upper bound, MoE)"
    assert table[col].notna().tolist() == [True, False]


def finished_moe_runs(runs, scores):
    """Fake finished runs: scores = {row: [seed 0, 1, 2 ES-tune auto]}."""
    for row, vals in scores.items():
        for s, v in enumerate(vals):
            folder = runs / f"exp{row}_moe_s{s}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "summary.json").write_text(json.dumps({"es_tune_full": {"auto": v}} if v is not None else {}))


def test_pick_best_picks_the_best_mean_and_says_why(tmp_path, capsys):
    from baselines import pick_best

    runs = tmp_path / "runs"
    finished_moe_runs(runs, {"2d": [50, 51, 52], "3d": [55, 54, None], "4d": [53, 53, 53]})
    with pytest.raises(SystemExit) as e:
        pick_best.main(["--runs", str(runs), "--plan"])
    assert e.value.code == pick_best.EXIT_NOT_READY and "exp3d_moe_s2" in capsys.readouterr().err

    finished_moe_runs(runs, {"3d": [55, 54, 53]})
    pick_best.main(["--runs", str(runs), "--plan"])
    out = capsys.readouterr()
    assert out.out.strip() == "mixed gan1_es_manual,gan1_es_auto,gan2_vizwiz none 3d"
    p = json.loads((runs / "moe_pick.json").read_text())
    assert p["picked"] == "3d" and p["scores"]["3d"]["mean"] == 54 and p["scores"]["2d"]["seeds"]["2"] == 52
    assert p["reason"].startswith("3d has the best mean es_tune_auto over its 3 seeds (3d 54.00, 4d 53.00, 2d 51.00)")
    entry = (runs / "moe_pick.md").read_text()
    assert "rows 8 / 9a-c train on 3d's data" in entry and "s2 53.00" in entry and "previous" not in p

    pick_best.main(["--runs", str(runs)])                         # the same scores: unchanged
    assert "Pick unchanged" in capsys.readouterr().err
    finished_moe_runs(runs, {"4d": [60, 60, 60]})                  # a re-run changed the scores: a new pick, flagged
    pick_best.main(["--runs", str(runs)])
    assert "WARNING: the pick changed from 3d" in capsys.readouterr().err
    p = json.loads((runs / "moe_pick.json").read_text())
    assert p["picked"] == "4d" and p["previous"]["picked"] == "3d"
    assert "Replaces the earlier pick 3d" in (runs / "moe_pick.md").read_text()

    finished_moe_runs(runs, {"2d": [60, 60, 60]})                  # a tie: the row named first wins
    assert pick_best.pick(["2d", "3d", "4d"], runs=runs)["picked"] == "2d"


def test_plan_trains_the_moe_ablations_on_the_picked_data(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS, STEPS="train", JOBS="4", FAKE_SLEEP="0.05")
    assert r.returncode == 1 and r.stdout.strip().splitlines()[-1].endswith("failed: train_2b_s1"), r.stdout
    assert "PICK  3d's data" in r.stdout and "Waiting for the pick" not in r.stdout
    assert json.loads((runs / "moe_pick.json").read_text())["picked"] == "3d"
    gan = ",".join(f"synthetic/{s}" for s in GAN_SETS)
    args8 = (runs / "exp8_moe_s1/args.txt").read_text()
    assert f"--seed 1 --workers 2 --moe-gates=fixed --data-from=3d --extra {gan} --extra-mode none" in args8
    assert "--moe-settings=dropout" in (runs / "exp9b_moe_s2/args.txt").read_text()
    assert "--moe-flaw-labels" in (runs / "exp9c_moe_s0/args.txt").read_text()
    assert "--moe" not in (runs / "exp3d_moe_s0/args.txt").read_text()   # the default MoE: no options
    # the ablations start only once every 2d / 3d / 4d run is done
    trains = [s for s in started(r.stdout) if s.startswith("train_")]
    last_source = max(i for i, s in enumerate(trains) if s.split("_")[1] in ("2d", "3d", "4d"))
    first_ablation = min(i for i, s in enumerate(trains) if s.split("_")[1] in MOE_ABLATIONS)
    assert last_source < first_ablation


def test_plan_moe_upper_bound_step(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS, ONLY="3d_s0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["train_3d_s0", "test_3d_s0", "manual_3d_s0", "upper_3d_s0"]
    assert (runs / "exp3d_moe_s0/test_summary_manual_settings.json").exists()
    finished_moe_runs(runs, {"2d": [50, 50, 50], "3d": [56, 56, 56], "4d": [52, 52, 52]})
    for row, seed in (("9a", 0), ("8", 0), ("9b", 0)):              # no upper bound without settings in the router
        r, _ = run_plan(tmp_path, sets=GAN_SETS, ONLY=f"_{row}_s{seed}")   # (not 19a's)
        want = [f"train_{row}_s0", f"test_{row}_s0", f"manual_{row}_s0"] + (["upper_9b_s0"] if row == "9b" else [])
        assert started(r.stdout) == want, r.stdout + r.stderr


def test_plan_labels_the_vizwiz_qa_photos_once_before_row_vizqa(tmp_path):
    r, runs = run_plan(tmp_path, ONLY="vizqa_a_s0", STEPS="train")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["vizqa_labels", "train_vizqa_a_s0", "test_vizqa_a_s0"]
    assert (tmp_path / "data/baselines/index/vizwiz_qa.csv").exists()
    assert "--mode clean --seed 0" in (runs / "expvizqa_a_resnet50_s0/args.txt").read_text()
    assert "--train-data=vizqa" in (runs / "expvizqa_a_resnet50_s0/args.txt").read_text()
    assert "--tests es_test_auto,vizwiz " in (runs / "expvizqa_a_resnet50_s0/test_args.txt").read_text()
    again, _ = run_plan(tmp_path, ONLY="vizqa_c_s1", STEPS="train")
    assert started(again.stdout) == ["train_vizqa_c_s1", "test_vizqa_c_s1"] and "SKIP  vizqa_labels" in again.stdout
    other, _ = run_plan(tmp_path, ONLY="2a_s0", STEPS="train")       # other rows never make them
    assert "vizqa_labels" not in other.stdout


def test_plan_film_is_optional_and_gets_the_upper_bound(tmp_path):
    """Row film (ResNet-50 + FiLM) runs only with OPTIONAL=1, and gets the settings upper bound like the MoE."""
    r, _ = run_plan(tmp_path, ONLY="film_a_s0")
    assert r.returncode == 0 and not started(r.stdout), r.stdout + r.stderr
    r, runs = run_plan(tmp_path, OPTIONAL="1", ONLY="film_a_s0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert started(r.stdout) == ["train_film_a_s0", "test_film_a_s0", "manual_film_a_s0", "upper_film_a_s0"]
    assert "--model resnet50_film --mode mixed" in (runs / "expfilm_a_resnet50_film_s0/args.txt").read_text()


def test_progress_board_shows_the_moe_pick(tmp_path):
    import os
    import time

    from baselines import progress

    runs, data, now = tmp_path / "runs", tmp_path / "data", time.time()
    (runs / "logs/status").mkdir(parents=True)
    (runs / "logs/plan_state").write_text(f"pid={os.getpid()}\njobs=2\nsteps=train,manual\noptional=\n")
    get = {(r.row.row, r.seed): r for r in progress.collect_runs(runs=runs, data=data, now=now)[0]}
    assert get["8", 0].state == "waiting" and get["8", 0].detail == "pick of 2d / 3d / 4d"
    assert [s.name for s in get["2d", 0].steps] == ["train_2d_s0", "test_2d_s0", "manual_2d_s0", "upper_2d_s0"]
    assert [s.name for s in get["9a", 0].steps] == ["train_9a_s0", "test_9a_s0", "manual_9a_s0"]
    text = progress.render(*progress.collect_runs(runs=runs, data=data, now=now), now=now, width=120)
    assert "waiting for pick" in text and "Waiting for the pick of 2d / 3d / 4d" in text

    (runs / "moe_pick.json").write_text(json.dumps({"candidates": ["2d", "3d", "4d"], "picked": "3d",
                                                    "reason": "3d has the best mean."}))
    get = {(r.row.row, r.seed): r for r in progress.collect_runs(runs=runs, data=data, now=now)[0]}
    assert get["8", 0].state == "queued"
    text = progress.render(*progress.collect_runs(runs=runs, data=data, now=now), now=now, width=120)
    assert "MoE pick: 3d's data for the rows that take the best of 2d, 3d, 4d. 3d has the best mean." in text


PRESENTATION = [f"{r}_s{s}" for s in range(3) for r in ("2d", "3d", "4d", "5d")]


def test_table_presentation_set_in_run_order():
    from baselines.table import plan_lines, read_first

    assert [f"{r}_s{s}" for r, s in read_first()] == PRESENTATION + ["8_s0", "9a_s0"]
    assert [x for x in plan_lines() if x.startswith("first ")][-2:] == ["first 8 0", "first 9a 0"]


def test_plan_runs_the_presentation_set_first(tmp_path):
    r, runs = run_plan(tmp_path, sets=GAN_SETS + DIFF_SETS, JOBS="4", FAKE_SLEEP="0.05")
    assert r.returncode == 1, r.stdout + r.stderr                          # 2b_s1 fails, as always
    steps = started(r.stdout)
    moe_trains = [s[6:] for s in steps if s.startswith("train_") and arch_of(s[6:].rsplit("_s", 1)[0]) == "moe"]
    assert moe_trains[:12] == PRESENTATION                                 # 2d / 3d / 4d / 5d, seed by seed
    assert set(moe_trains[12:14]) == {"8_s0", "9a_s0"}                     # then the two ablations
    # then everything else: 2d-5d, 14d-16d, 20d and 8 / 9a-c on 3 seeds; the grid and row cfix on seed 0; rows blv,
    # unseen and hard on 3 seeds (21d / 22d wait: their sets aren't made here)
    assert len(moe_trains) == 3 * 12 + len(TUNE_ROWS) + len(CFIX_ROWS) + 3 * len(BLV_MOE + UNSEEN_MOE + HARD_MOE)
    # the presentation set's ES-test manual tests wait until all of it has been queued for training
    assert steps.index("manual_2d_s0") > steps.index("train_5d_s2")
    assert steps.index("upper_2d_s0") > steps.index("train_5d_s2")
    assert "upper_8_s0" not in steps and "upper_9a_s0" not in steps and "upper_9b_s0" in steps
    snaps = [m for _, _, m in together(runs)]
    assert max(m.count("moe") for m in snaps) == 2                         # two MoEs share the GPU


def test_progress_board_marks_the_presentation_set(tmp_path):
    import os
    import time

    from baselines import progress

    runs, data, now = tmp_path / "runs", tmp_path / "data", time.time()
    (runs / "logs/status").mkdir(parents=True)
    (runs / "logs/plan_state").write_text(f"pid={os.getpid()}\njobs=2\nsteps=train,manual\noptional=\n")
    all_runs, state = progress.collect_runs(runs=runs, data=data, now=now)
    assert {(r.row.row, r.seed) for r in all_runs if r.first} == \
        {(r, s) for r in ("2d", "3d", "4d", "5d") for s in range(3)} | {("8", 0), ("9a", 0)}
    text = progress.render(all_runs, state, color=False, now=now, width=120)
    assert "Presentation set (* rows): 0 of 14 runs done   ETA ~" in text and "(+ waiting for the pick)" in text
    assert any(re.match(r"2d\* +moe ", line) for line in text.splitlines())
    assert any(re.match(r"9b +moe ", line) for line in text.splitlines())


def _bits(n, seed):
    return np.random.default_rng(seed).integers(0, 2, (n, 64)).astype(bool)


def test_flaw_split_keeps_test_photos_and_their_near_duplicates_out():
    from baselines.flaw_split import assign_splits, check_split
    names = [f"VizWiz_x_{i:03d}.jpg" for i in range(40)]
    bits = _bits(40, 0)
    test = set(names[:5])
    bits[5] = bits[0]                       # an exact copy of a test photo
    bits[6] = bits[1]
    bits[6, :6] = ~bits[6, :6]              # 6 bits off: still a near-duplicate
    bits[7] = bits[2]
    bits[7, :20] = ~bits[7, :20]            # 20 bits off: a different photo
    flat, ok = np.zeros(40, bool), np.ones(40, bool)
    flat[8], bits[8] = True, bits[3]        # near-blank: its hash is noise, never matched
    ok[9] = False
    split, hamming, nearest = assign_splits(names, test, bits, flat, ok)
    by = dict(zip(names, split, strict=True))
    assert all(by[n] == "test" for n in test)
    assert by[names[5]] == by[names[6]] == "dropped_near_duplicate" and nearest[5] == names[0] and hamming[6] == 6
    assert by[names[7]] in ("fit", "val") and by[names[8]] in ("fit", "val") and by[names[9]] == "dropped_unreadable"
    kept = [n for n in names if by[n] in ("fit", "val")]
    assert sum(by[n] == "val" for n in kept) == round(0.2 * len(kept))
    assert split == assign_splits(names, test, bits, flat, ok)[0]    # the same split every time
    df = pd.DataFrame({"name": names, "split": split, "hamming": hamming, "flat": flat})
    check_split(df, test)
    leaky = df.copy()
    leaky.loc[5, "split"] = "fit"
    with pytest.raises(AssertionError):
        check_split(leaky, test)
    leaky = df.copy()
    leaky.loc[0, "split"] = "val"
    with pytest.raises(AssertionError):
        check_split(leaky, test)


def test_real_flaw_split_has_no_test_leak():
    """The split on disk (skipped where the data isn't): no test photo or near-duplicate in fit / val."""
    from baselines.common import index_dir
    from baselines.flaw_split import NEAR, SPLIT_CSV, read_split
    if not (index_dir() / SPLIT_CSV).exists() or not (index_dir() / "vizwiz_test.csv").exists():
        pytest.skip("no VizWiz flaw split on this machine")
    df = read_split()                                   # runs check_split
    test = set(pd.read_csv(index_dir() / "vizwiz_test.csv").name)
    used = df[df.split.isin(["fit", "val"])]
    assert not set(used.name) & test and set(df[df.split == "test"].name) == test
    assert not ((used.hamming >= 0) & (used.hamming <= NEAR) & ~used.flat).any()
    assert not set(df[df.split == "fit"].name) & set(df[df.split == "val"].name)


def test_flaw_check_on_test_needs_final(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    from baselines import flaw_check
    with pytest.raises(SystemExit) as e:
        flaw_check.main(["--split", "test", "--out", str(tmp_path / "out")])
    assert "--final" in str(e.value.code)
    assert not list(tmp_path.rglob("test_access.log")) and not (tmp_path / "out").exists()


def test_flaws_stack_and_vizwiz_weights_are_refused():
    from dataclasses import replace

    from baselines.augment import FLAWS, FLAWS_MODEL, apply_flaws, random_flaw
    with pytest.raises(ValueError):
        random_flaw(Image.new("RGB", (32, 32)), np.random.default_rng(0), weights="vizwiz")
    fm = replace(FLAWS_MODEL, p_second=1.0, pair_weights={"blur+framing": 1.0})
    names = {random_flaw(Image.new("RGB", (32, 32), (90, 120, 150)), np.random.default_rng(i), p_clean=0,
                         flaws=["blur", "framing"], fm=fm)[1] for i in range(20)}
    assert names == {"blur+framing"}
    names = {random_flaw(Image.new("RGB", (32, 32)), np.random.default_rng(i), p_clean=0, fm=fm)[1] for i in range(40)}
    assert "blur+framing" in names and all(n.count("+") <= 1 and set(n.split("+")) <= set(FLAWS) for n in names)
    out = apply_flaws(Image.new("RGB", (32, 32), (90, 120, 150)), ["blur", "framing"], np.random.default_rng(0), fm)
    assert out.size == (32, 32)


def test_export_refuses_to_resume_a_set_made_with_other_flaws(tmp_path):
    from baselines.export import check_flaw_stamp
    new = tmp_path / "systematic_v9_mixed"
    check_flaw_stamp(new, "mixed")                       # a new set: records the FlawModel
    check_flaw_stamp(new, "mixed")                       # the same FlawModel: resumes
    (new / "flaw_model.json").write_text('{"version": 1}')
    with pytest.raises(SystemExit):
        check_flaw_stamp(new, "mixed")
    old = tmp_path / "systematic_mixed"                  # made before the record existed
    img(old / "n01443537" / "a_v0.jpg", 1)
    with pytest.raises(SystemExit):
        check_flaw_stamp(old, "mixed")
    check_flaw_stamp(old, "camera")                      # camera copies don't use the flaws


def test_scene_step_pastes_an_object_and_versions_1_to_3_draw_nothing_for_it():
    from dataclasses import replace

    from baselines.augment import FLAWS_MODEL, FlawModel, flawed_photo
    from baselines.scene import in_scene, object_mask
    photo = np.zeros((64, 64, 3), np.uint8)
    photo[16:48, 16:48] = (200, 40, 40)                              # a red object on black
    m = object_mask(photo.astype(np.float32) / 255)
    assert m.shape == (64, 64) and m[32, 32] > 0.9 and m[1, 1] < 0.2
    bg = np.full((3, 160, 160, 3), (30, 120, 30), np.uint8)          # green scenes
    fm = replace(FLAWS_MODEL, p_scene=1.0)
    out = np.asarray(in_scene(Image.fromarray(photo), np.random.default_rng(0), fm, bg=bg))
    assert out.shape == (64, 64, 3) and out[2, 2, 1] > 100 and out[32, 32, 0] > out[32, 32, 1]
    for fm in (FlawModel(version=1), FlawModel()):                   # p_scene 0: the same draws as before
        a, b = np.random.default_rng(3), np.random.default_rng(3)
        flawed_photo(Image.fromarray(photo), "blur", a, fm)
        from baselines.augment import apply_flaws, with_second
        apply_flaws(Image.fromarray(photo), with_second("blur", b, fm), b, fm)
        assert a.random() == b.random()


def test_set_check_on_test_needs_final(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(tmp_path))
    from baselines import set_check
    with pytest.raises(SystemExit) as e:
        set_check.main(["--sets", "a=x.csv", "--split", "test", "--out", str(tmp_path / "out")])
    assert "--final" in str(e.value.code)
    assert not list(tmp_path.rglob("test_access.log")) and not (tmp_path / "out").exists()


def test_fid_matches_pytorch_fid(monkeypatch):
    """Our FID equals pytorch-fid's calculate_frechet_distance (run with the old sqrtm(..., disp=False) API it
    expects), on a full-rank and a singular covariance."""
    from scipy import linalg

    from baselines.common import fid, frechet_distance
    pf = pytest.importorskip("pytorch_fid.fid_score")
    sqrtm = linalg.sqrtm

    class OldScipy:
        @staticmethod
        def sqrtm(x, disp=True):
            return (sqrtm(x), 0.0) if disp is False else sqrtm(x)
    monkeypatch.setattr(pf, "linalg", OldScipy)
    for seed, (n, d) in enumerate([(400, 32), (60, 128)]):
        rng = np.random.default_rng(seed)
        a, b = rng.normal(size=(n, d)), rng.normal(0.3, 1.5, size=(n, d))
        stats = (a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))
        theirs = float(pf.calculate_frechet_distance(*stats))
        assert fid(a, b) == pytest.approx(theirs, rel=1e-9)
        assert frechet_distance(*stats) == fid(a, b)
    x = np.random.default_rng(3).normal(size=(200, 8))
    assert fid(x, x) == pytest.approx(0, abs=1e-6)


def test_set_check_fid_only_with_enough_photos():
    from baselines.set_check import combined_markdown, fids
    rng = np.random.default_rng(0)
    real, ours, clean = rng.normal(size=(50, 4)), rng.normal(0.1, size=(50, 4)), rng.normal(1, size=(50, 4))
    r = fids(ours, clean, real, fid_min=50)
    assert 0 < r["fid"] < r["fid_tiny_clean"] and 0 < r["gap_closed"] < 1
    none = fids(ours, clean, real[:49], fid_min=50)
    assert none["fid"] is None and none["fid_tiny_clean"] is None and none["gap_closed"] is None
    kid = {"kid": 0.01, "kid_tiny_clean": 0.02, "gap_closed": 0.5}
    pr = {"precision": 0.5, "recall": 0.5}
    res = {s: {"n": 50, "probe_auc": 0.7, "per_flaw": {}, "all": {"inception_kid": kid, "clip_kid": kid,
                                                                     "precision_recall": pr, "inception_fid": f}}
           for s, f in (("a", r), ("b", none))}
    md = combined_markdown(res, argparse.Namespace(ref="es", split="val", n=50, res=64, seed=0, fid_min=50))
    assert "| FID | Tiny clean FID |" in md and f"| {r['fid']:.1f} | {r['fid_tiny_clean']:.1f} |" in md
    assert "| b | 50 | 10.0 | +50% | n/a | n/a | n/a |" in md


def test_fid_all(root, monkeypatch):
    """fid_all on the fake root, with a small fixed feature extractor in place of Inception: a set against itself
    is ~0, the VizWiz reference is exactly the val split (no test or fit photo), features are cached."""
    import torch

    from baselines import fid_all
    from baselines.flaw_split import SPLIT_CSV

    class Pool(torch.nn.Module):          # 12 features: the mean colour of each image quarter
        def forward(self, x):
            return [torch.nn.functional.adaptive_avg_pool2d(x, 2)]
    monkeypatch.setattr(fid_all, "inception", lambda device: Pool())
    test_names = list(pd.read_csv(root / "baselines/index/vizwiz_test.csv").name)
    rows = [{"name": n, "split": "test"} for n in test_names]
    for split, k0 in (("fit", 1000), ("val", 2000)):
        for k in range(k0, k0 + 30):
            name = f"VizWiz_train_{k:08d}.jpg"
            img(root / "vizwiz/images/train" / name, 300 + k)
            rows.append({"name": name, "split": split})
    split = pd.DataFrame(rows).assign(flags="none", hamming=-1, nearest_test="", flat=False)
    split.to_csv(root / "baselines/index" / SPLIT_CSV, index=False)
    val = sorted(r["name"] for r in rows if r["split"] == "val")
    (root / "synthetic/same").mkdir(parents=True)
    pd.DataFrame({"path": [f"vizwiz/images/train/{n}" for n in val]}).to_csv(
        root / "synthetic/same/index_train.csv", index=False)
    out = root / "fid"
    fid_all.main(["--sets", "same=synthetic/same/index_train.csv", "--out", str(out), "--workers", "0",
                  "--kid-subsets", "5", "--device", "cpu"])
    res = json.loads((out / "fid_all.json").read_text())
    r = res["results"]
    assert list(r) == ["clean_tiny", "same"]
    assert res["reference_n"] == {"vizwiz": 30, "es": len(fid_all.es_tune_paths())}
    assert abs(r["same"]["fid_vizwiz"]) < 1e-6 < r["clean_tiny"]["fid_vizwiz"]
    assert r["clean_tiny"]["n"] == 54 and r["clean_tiny"]["fid_es"] is not None
    ref = np.load(out / "features/ref_vizwiz_64.npz")["paths"]
    assert sorted(p.rsplit("/", 1)[-1] for p in ref) == val                   # never a test or fit photo
    assert "| same | 30 | 0.00 |" in (out / "fid_all.md").read_text()
    fid_all.main(["--sets", "same=synthetic/same/index_train.csv", "--out", str(out), "--workers", "0",
                  "--kid-subsets", "5", "--device", "cpu"])     # cached: same numbers
    assert json.loads((out / "fid_all.json").read_text())["results"] == r
    split.loc[split.name == test_names[0], "split"] = "val"           # a test photo in val is refused
    split.to_csv(root / "baselines/index" / SPLIT_CSV, index=False)
    with pytest.raises((AssertionError, fid_all.Leak)):
        fid_all.vizwiz_val_paths()


class _FakeClip:
    """CLIP's interface (preprocess, model.encode_image) with a small fixed feature: colour means of a 4x4 grid."""

    def __init__(self):
        import torch
        from torchvision import transforms
        self.preprocess = transforms.ToTensor()

        class Model(torch.nn.Module):
            def encode_image(self, x):
                return torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)
        self.model = Model()


def _fake_models(monkeypatch):
    import torch

    from baselines import realism_report as rr

    class Pool(torch.nn.Module):          # 12 features: the mean colour of each image quarter
        def forward(self, x):
            return [torch.nn.functional.adaptive_avg_pool2d(x, 2)]

    class Object(torch.nn.Module):        # 200 scores from the mean colour: a fixed, untrained "classifier"
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.fc = torch.nn.Linear(3, 200)

        def forward(self, x):
            return self.fc(x.mean((2, 3)))
    monkeypatch.setattr(rr, "inception", lambda device: Pool())
    monkeypatch.setattr(rr, "clip_model", lambda device: _FakeClip())
    monkeypatch.setattr(rr, "object_model", lambda device: Object().eval())


def _fake_gans(root, res=32):
    """Two GAN configs whose model/last.pt hold a randomly initialised D_B (ImageDiscriminator) and GAN 1 D
    (PatchDiscriminator), saved as generation.gan.train saves them. Returns (cyclegan config, gan_es config)."""
    import torch
    import yaml

    from generation.gan.models import ImageDiscriminator, PatchDiscriminator
    from generation.gan.settings import COND_DIM
    torch.manual_seed(0)
    out = []
    for name, mode, ck in (("cyc", "cyclegan", {"D_B": ImageDiscriminator().state_dict()}),
                           ("es", "gan_es", {"D": PatchDiscriminator(meta_dim=COND_DIM).state_dict(),
                                             "cond_dim": COND_DIM})):
        (root / f"gans/{name}/model").mkdir(parents=True)
        torch.save({**ck, "train": {"res": res}}, root / f"gans/{name}/model/last.pt")
        cfg = root / f"{name}.yaml"
        cfg.write_text(yaml.safe_dump({"mode": mode, "output_dir": f"gans/{name}", "seed": 0}))
        out.append(str(cfg))
    return out


def test_realism_report(root, monkeypatch):
    """realism_report end to end on the fake root with small fixed models and random discriminators: every file is
    written, a set made of the VizWiz val photos themselves has FID ~0 and discriminator AUC exactly 0.5 against them,
    GAN 1's discriminator judges only the camera-style set (vs ES), the measured VizWiz reference is exactly the val
    split (never a test or fit photo), a missing checkpoint skips its metric without stopping the run."""
    from baselines import realism_report as rr
    from baselines.flaw_split import SPLIT_CSV
    from generation.gan.settings import grid
    _fake_models(monkeypatch)
    cyc, gan_es = _fake_gans(root)
    test_names = list(pd.read_csv(root / "baselines/index/vizwiz_test.csv").name)
    rows = [{"name": n, "split": "test", "flags": "unknown"} for n in test_names]
    for split, k0 in (("fit", 1000), ("val", 2000)):
        for k in range(k0, k0 + 30):
            name = f"VizWiz_train_{k:08d}.jpg"
            img(root / "vizwiz/images/train" / name, 300 + k)
            rows.append({"name": name, "split": split, "flags": ["none", "BLR", "BLR|FRM"][k % 3]})
    split = pd.DataFrame(rows).assign(hamming=-1, nearest_test="", flat=False)
    split.to_csv(root / "baselines/index" / SPLIT_CSV, index=False)
    val = sorted(r["name"] for r in rows if r["split"] == "val")
    (root / "synthetic/same").mkdir(parents=True)
    pd.DataFrame({"path": [f"vizwiz/images/train/{n}" for n in val], "label": 0}).to_csv(
        root / "synthetic/same/index_train.csv", index=False)
    tiny = pd.read_csv(root / "baselines/index/tiny_imagenet.csv").query("role == 'train'")
    flaws = ["clean", "blur", "camera", "blur+framing"]
    (root / "synthetic/hand").mkdir(parents=True)
    tiny.assign(flaw=[flaws[i % 4] for i in range(len(tiny))])[["path", "label", "flaw"]].to_csv(
        root / "synthetic/hand/index_train.csv", index=False)
    g, cam_rows = grid(), []                        # a camera-style set: <tiny stem>_v0.jpg + its camera
    for i, r in enumerate(tiny.head(24).itertuples()):
        stem = r.path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        img(root / f"synthetic/gan/images/{r.wnid}/{stem}_v0.jpg", 900 + i, size=64)
        manual = i % 2 == 0
        cam_rows.append({"path": f"synthetic/gan/images/{r.wnid}/{stem}_v0.jpg", "wnid": r.wnid, "label": r.label,
                         "role": "train", "source": "gan_es", "has_settings": manual,
                         "capture": "manual" if manual else "auto", "light": ["l1", "l5"][i // 2 % 2],
                         "iso": g["iso"][0] if manual else "", "shutter": g["shutter_s"][1] if manual else "",
                         "aperture": g["aperture"][2] if manual else ""})
    pd.DataFrame(cam_rows).to_csv(root / "synthetic/gan/index_train.csv", index=False)
    pd.DataFrame([{"Experiment": "14a", "Model": "resnet50", "ES-test auto % (10,000)": "40.0 ± 1.0",
                   "VizWiz % (55 classes)": "30.0 ± 2.0"},
                  {"Experiment": "22a", "Model": "resnet50", "ES-test auto % (10,000)": "41.5",
                   "VizWiz % (55 classes)": "33.5 ± 0.5"}]).to_csv(root / "results.csv", index=False)
    out = root / "report"
    rr.main(["--sets", "same=synthetic/same/index_train.csv", "hand_v3=synthetic/hand/index_train.csv",
             "gan_es_p0=synthetic/gan/index_train.csv", "--out", str(out), "--workers", "0", "--kid-subsets", "5",
             "--device", "cpu", "--min-real", "5", "--fid-min", "5", "--results", str(root / "results.csv"),
             "--cyclegan-config", cyc, "--gan-es-config", gan_es])
    for f in ["README.md", "report.md", "metrics.csv", "metrics.json", "per_set/same/same.md",
              "per_set/hand_v3/hand_v3.json", "per_set/clean_tiny/clean_tiny.md",
              *[f"figures/{n}.png" for n in ("distances", "discriminator", "precision_recall",
                                              "realism_vs_accuracy", "examples")]]:
        assert (out / f).exists(), f
    assert not (out / "figures/probes.png").exists()
    rep = json.loads((out / "metrics.json").read_text())
    r = rep["results"]
    assert list(r) == ["clean_tiny", "same", "hand_v3", "gan_es_p0"]
    assert rep["reference_n"]["vizwiz"] == 30 and rep["reference_n"]["es"] > 0
    assert rep["discriminators"] == {"d_b": str(root / "gans/cyc/model/last.pt"),
                                     "d_gan1": str(root / "gans/es/model/last.pt")}
    assert abs(r["same"]["refs"]["vizwiz"]["fid"]) < 1e-6 < r["clean_tiny"]["refs"]["vizwiz"]["fid"]
    assert r["clean_tiny"]["refs"]["vizwiz"]["fid_gap"] == 0 and r["same"]["refs"]["vizwiz"]["fid_gap"] > 0.99
    assert r["hand_v3"]["style"] == "BLV-style" and r["same"]["style"] == "other"
    assert r["gan_es_p0"]["style"] == "camera-style"
    # D_B: every set, both references; the val photos against themselves: exactly 0.5
    same = r["same"]["refs"]["vizwiz"]
    assert same["d_b_auc"] == 0.5 and same["d_b_auc_dist"] == 0 and same["n_d_b"] == 30
    for name in r:
        for ref in ("vizwiz", "es"):
            m = r[name]["refs"][ref]
            assert 0 <= m["d_b_auc"] <= 1 and m["d_b_auc_dist"] == pytest.approx(abs(m["d_b_auc"] - 0.5))
    # GAN 1: only the camera-style set, only against ES (VizWiz photos have no clean original or settings)
    g1 = r["gan_es_p0"]["refs"]
    assert 0 <= g1["es"]["d_gan1_auc"] <= 1 and g1["es"]["n_d_gan1"] == 24
    assert g1["vizwiz"]["d_gan1_auc"] is None and "no clean source/settings" in g1["vizwiz"]["d_gan1_note"]
    for name in ("clean_tiny", "same", "hand_v3"):
        for ref in ("vizwiz", "es"):
            assert r[name]["refs"][ref]["d_gan1_auc"] is None
            assert r[name]["refs"][ref]["d_gan1_note"] == rr.NO_CAMERA
    assert not any("cnn" in k or "clip_auc" in k for k in same)
    ref = np.load(out / "features/ref_vizwiz_64.npz")["paths"]
    assert sorted(p.rsplit("/", 1)[-1] for p in ref) == val                   # never a test or fit photo
    pf = r["hand_v3"]["per_flaw"]
    assert pf["blur"]["n_set"] == sum(i % 4 == 1 for i in range(len(tiny)))
    assert pf["blur"]["n_real"] == 20                                         # BLR and BLR|FRM photos
    assert pf["two flaws"]["n_real"] == 10 and pf["clean"]["n_real"] == 10
    assert pf["dark"]["na"] and pf["camera"]["n_real"] == rep["reference_n"]["es"]
    lines = {ln["row"]: ln for ln in rep["realism_vs_accuracy"]}
    assert lines["14a"]["vizwiz"] == 30.0 and lines["14a"]["vizwiz_std"] == 2.0
    assert lines["22a"]["es_test_auto"] == 41.5 and lines["22a"]["es_test_auto_std"] is None
    assert lines["22a"]["distances"]["vizwiz"]["clip_kid"] == r["hand_v3"]["refs"]["vizwiz"]["clip_kid"]
    assert "15a" in lines and lines["15a"]["vizwiz"] is None and "together" in lines["15a"]["extra"]
    csv = pd.read_csv(out / "metrics.csv")
    assert len(csv) == 8 and set(csv.reference) == {"vizwiz", "es"}
    assert {"d_b_auc", "d_b_auc_dist", "d_gan1_auc", "kid", "clip_kid", "object_kept"} <= set(csv.columns)
    assert not any("cnn" in c or "clip_auc" in c or "probe" in c for c in csv.columns)
    hv = csv[(csv.set == "hand_v3") & (csv.reference == "vizwiz")].iloc[0]
    assert hv.train_row == "22a" and hv.vizwiz_acc == 33.5
    md = (out / "report.md").read_text()
    assert "## Against VizWiz val (30 photos)" in md and "| 22a | hand-coded v3 | hand_v3 |" in md
    assert "Discriminator AUC, D_B (distance from 0.5)" in md and "| same | 30 | 0.0 |" in md
    assert "| 0.500 (0.000) | n/a (no clean source/settings) |" in md
    assert "### hand_v3" in md and "| **BLV-style** |" in md and "biased upward" in md
    assert "KID x1000" not in md and "Object kept" not in md and "CNN" not in md
    readme = (out / "README.md").read_text()
    assert "git " in readme and "Nothing skipped." in readme and "trained to fool D_B" in readme
    assert "probe" not in readme.lower() and "scikit" not in readme

    quick = ["--out", str(root / "r2"), "--workers", "0", "--kid-subsets", "5", "--device", "cpu",
             "--no-clean-tiny", "--sets", "same=synthetic/same/index_train.csv", "gone=synthetic/gone/index_train.csv",
             "--cyclegan-config", cyc, "--gan-es-config", gan_es]
    with pytest.raises(SystemExit) as e:                               # a missing set stops it before the start
        rr.main(quick)
    assert "gone" in str(e.value.code) and "--skip-missing" in str(e.value.code)
    assert not (root / "r2/features").exists()
    (root / "gans/cyc/model/last.pt").unlink()                         # a missing checkpoint skips only D_B
    rr.main(quick + ["--skip-missing"])
    rep2 = json.loads((root / "r2/metrics.json").read_text())
    assert list(rep2["results"]) == ["same"]
    m = rep2["results"]["same"]["refs"]["vizwiz"]
    assert m["d_b_auc"] is None and m["d_b_note"].startswith("n/a (no checkpoint at")
    assert m["fid"] is not None and m["precision"] is not None
    assert "- gone (synthetic/gone/index_train.csv):" in (root / "r2/README.md").read_text()
    assert "n/a (no checkpoint at" in (root / "r2/report.md").read_text()
    split.loc[split.name == test_names[0], "split"] = "val"           # a test photo in val is refused
    split.to_csv(root / "baselines/index" / SPLIT_CSV, index=False)
    with pytest.raises((AssertionError, rr.Leak)):
        rr.main(["--sets", "same=synthetic/same/index_train.csv", "--out", str(out), "--workers", "0",
                 "--device", "cpu", "--no-clean-tiny"])


def test_realism_distances_and_discriminator_auc(tmp_path):
    """A set against itself: FID ~0 and KID ~0 (far below a shifted set). Discriminator AUC: real photos = 1, so
    a discriminator that scores real higher gets 1.0; ties give 0.5. A bad config or checkpoint is n/a, not a crash.
    The discriminator inputs are [-1, 1] at the training res, as generation.gan.train saw them."""
    import torch

    from baselines.realism_report import DiscInputs, disc_auc, distances, load_discriminator, parse_mean_std
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2000, 16))
    b = rng.normal(0.5, 1, size=(2000, 16))
    args = argparse.Namespace(seed=0, kid_subsets=20)
    same = distances({"inception": a, "clip": a}, {"inception": a, "clip": a}, args)
    other = distances({"inception": a, "clip": a}, {"inception": b, "clip": b}, args)
    assert abs(same["fid"]) < 1e-6 and abs(same["kid"]) < 0.05 * other["kid"]
    assert abs(same["clip_kid"]) < 0.05 * other["clip_kid"]
    assert disc_auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == (1.0, 0.5)
    assert disc_auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == (0.0, 0.5)
    assert disc_auc(np.ones(5), np.ones(7)) == (0.5, 0.0)
    assert disc_auc(np.ones(5), np.zeros(0)) == (None, None)
    assert parse_mean_std("45.2 ± 1.1") == (45.2, 1.1) and parse_mean_std("") == (None, None)

    (tmp_path / "bad.yaml").write_text("mode: gan_es\noutput_dir: " + str(tmp_path / "nowhere") + "\n")
    assert load_discriminator("d_b", str(tmp_path / "bad.yaml"), "cpu").startswith("n/a (")    # wrong mode
    assert "no checkpoint" in load_discriminator("d_gan1", str(tmp_path / "bad.yaml"), "cpu")
    (tmp_path / "nowhere/model").mkdir(parents=True)
    torch.save({"G": {}, "train": {"res": 32}}, tmp_path / "nowhere/model/last.pt")             # no "D" in it
    assert load_discriminator("d_gan1", str(tmp_path / "bad.yaml"), "cpu").startswith("n/a (could not load D")
    assert load_discriminator("d_b", str(tmp_path / "gone.yaml"), "cpu").startswith("n/a (config")

    img(tmp_path / "photo.jpg", 1, size=80)
    x = DiscInputs([str(tmp_path / "photo.jpg")], 32)[0]
    assert x.shape == (3, 32, 32) and x.min() >= -1 and x.max() <= 1 and x.min() < -0.5
    cam = {"mode": "auto_exposure", "light": "l5", "iso": None, "shutter_s": None, "aperture": None}
    im, clean, cond = DiscInputs([(str(tmp_path / "photo.jpg"), str(tmp_path / "photo.jpg"), cam)], 32)[0]
    assert im.shape == clean.shape == (3, 32, 32) and cond.tolist() == [0, 0, 0, 0, -1, 1]


def test_gradcam_maps_and_run(root):
    """Grad-CAM on an untrained MoE: map shapes and range, then the whole run (pictures + summary)."""
    import torch

    from baselines import gradcam
    from baselines.moe import MoE

    model = MoE(pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    res = gradcam.moe_cams(model, x, torch.tensor([0, 1]))
    assert res["expert"].shape == (2, 4, 2, 2) and res["router"].shape == (2, 4, 4, 4)
    assert (res["expert"] >= 0).all() and (res["router"] >= 0).all()
    m = gradcam.normalise(res["expert"])
    assert m.min() >= 0 and m.max() <= 1
    assert gradcam.moe_cams(MoE(pretrained=False, gates="fixed"), x)["router"] is None
    same = torch.rand(1, 1, 3, 3).expand(1, 4, 3, 3)
    assert abs(float(gradcam.map_similarity(same)[0]) - 1) < 1e-5

    run = root / "runs/baselines/exp2d_moe_s0"
    run.mkdir(parents=True)
    torch.save({"model": "moe", "model_kwargs": {}, "state_dict": model.state_dict(), "config": {"img_size": 64}},
               run / "best.pt")
    assert gradcam.main(["--per-flaw", "1", "--device", "cpu", "--tile", "48"]) == 0   # 3d, 4d missing: skipped
    out = run / "gradcam"
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["groups"]) == set(gradcam.GROUPS)
    assert {p.name for p in out.glob("*.png")} == {f"{g}.png" for g in gradcam.GROUPS}
    g = summary["groups"]["blur"]
    assert g["n"] == 1 and abs(sum(g["router_probs"].values()) - 1) < 1e-3


def test_expert_check(root):
    """Each expert alone and drift on an untrained MoE: drift 0 against itself, only the changed expert moves,
    then a whole run (summary.json, summary.md)."""
    import copy

    import torch

    from baselines import expert_check
    from baselines.moe import MoE, grad_norms

    model = MoE(pretrained=False)
    start = copy.deepcopy(model)
    d = expert_check.drift(model, start)
    assert d["trunk"] == 0 and all(v["layer4"] == 0 for v in d["experts"].values())
    with torch.no_grad():
        for p in model.experts[2].layer4.parameters():
            p.mul_(1.1)
    d = expert_check.drift(model, start)
    assert abs(d["experts"]["e2"]["layer4"] - 0.1) < 1e-3 and d["experts"]["e0"]["layer4"] == 0
    assert set(d["experts"]["e2"]["blocks"]) == {"0", "1", "2"}
    assert set(expert_check.heads(model)["pair_distance"]) == {"e0-e1", "e0-e2", "e0-e3", "e1-e2", "e1-e3", "e2-e3"}

    # Gradient norms: an expert no photo was sent to gets 0.
    out = model.head(model.trunk(torch.randn(2, 3, 64, 64)))
    out["logits"].sum().backward()
    g = grad_norms(model)
    assert g.shape == (5,) and g[-1] > 0
    unused = [k for k in range(4) if not (out["weights"][:, k] > 0).any()]
    assert all(g[k] == 0 for k in unused)

    run = root / "runs/baselines/exp2d_moe_s0"
    run.mkdir(parents=True)
    torch.save({"model": "moe", "model_kwargs": {}, "state_dict": start.state_dict(),
                "config": {"img_size": 64, "no_pretrained": True}}, run / "best.pt")
    assert expert_check.main(["--device", "cpu", "--workers", "0", "--batch-size", "8"]) == 0   # 3d, 4d: skipped
    summary = json.loads((run / "expert_check/summary.json").read_text())
    assert set(summary["sets"]) == {"holdout_clean", "holdout_damaged", "es_tune"}
    es = summary["sets"]["es_tune"]
    assert {"all", "manual", "auto"} <= set(es)
    assert abs(sum(es["all"]["router_top1_share"].values()) - 100) < 0.1
    assert summary["drift"] is None and "Each expert alone" in (run / "expert_check/summary.md").read_text()
    r = summary["routing_info"]["holdout_damaged"]                  # router top-1 vs flaw
    assert r["n"] == summary["sets"]["holdout_damaged"]["all"]["n"] and 0 <= r["nmi"] <= 1
    assert sum(map(sum, r["table"].values())) == r["n"] and summary["routing_note"] is None
    assert "Did the router split the photos by flaw" in (run / "expert_check/summary.md").read_text()
    s = dict(summary, routing_info={"holdout_damaged": routing_info_collapsed()})
    assert "**Router collapsed** on holdout_damaged (1 expert used)" in expert_check.to_markdown(s)


def test_routing_figure(root):
    """The routing + Grad-CAM figure on untrained 20d / 14a models: every file, routing shares that add up, the
    NMI on single-flag photos only, and the same Grad-CAM photos on a rerun."""
    import torch

    from baselines import routing_figure
    from baselines.models import build_model
    from baselines.moe import MoE

    runs = root / "runs/baselines"
    for run, name, model in [("exp20d_moe_s0", "moe", MoE(pretrained=False)),
                             ("exp14a_resnet50_s0", "resnet50", build_model("resnet50", pretrained=False))]:
        (runs / run).mkdir(parents=True)
        torch.save({"model": name, "model_kwargs": {}, "state_dict": model.state_dict(),
                    "config": {"img_size": 64, "mode": "clean"}}, runs / run / "best.pt")
    load = {"e0": 0.4, "e1": 0.3, "e2": 0.2, "e3": 0.1}
    (runs / "exp20d_moe_s0/history.json").write_text(json.dumps(
        [{"epoch": e, "routing": {"expert_load": load}} for e in (1, 2)]))
    args = ["--device", "cpu", "--workers", "0", "--batch-size", "4", "--shuffles", "20", "--no-download"]
    assert routing_figure.main(args) == 0
    out = runs / "figure_routing_gradcam"

    routing = pd.read_csv(out / "routing_by_condition.csv").set_index("condition")
    assert list(routing.index) == ["all VizWiz", *routing_figure.CONDITIONS, routing_figure.ES_AUTO]
    assert routing.loc["all VizWiz", "n"] == 3 and routing.loc["blur", "n"] == 1 and routing.loc["dark", "n"] == 0
    assert routing.loc[routing_figure.ES_AUTO, "n"] == 3
    for cond in ["all VizWiz", "blur", "none", routing_figure.ES_AUTO]:
        top1 = routing.loc[cond, [f"top1_e{k}_pct" for k in range(4)]]
        gates = routing.loc[cond, [f"mean_gate_e{k}" for k in range(4)]]
        assert abs(top1.sum() - 100) < 0.1 and abs(gates.sum() - 1) < 1e-3
    nmi = json.loads((out / "routing_nmi.json").read_text())
    assert nmi["n"] == 2 and nmi["left_out"] == 1 and nmi["shuffled"]["n"] == 20   # "unknown" left out
    assert pd.read_csv(out / "expert_load_by_epoch.csv").e0.tolist() == [0.4, 0.4]
    acc = pd.read_csv(out / "expert_accuracy_vizwiz.csv").set_index("model")
    assert {"MoE", "e0", "e3", "any expert correct", "1a", "14a s0"} <= set(acc.index) and acc.loc["n", "all"] == 3
    assert (acc.loc["any expert correct", "all"] >= acc.loc[[f"e{k}" for k in range(4)], "all"]).all()

    photos = (out / "gradcam_photos.txt").read_text()
    assert [line.split("\t")[0] for line in photos.splitlines()[1:]] == ["none", "blur"]
    assert {p.name for p in out.glob("gradcam_*.png")} == {"gradcam_none.png", "gradcam_blur.png",
                                                           "gradcam_grid.png"}
    g = json.loads((out / "gradcam_summary.json").read_text())["photos"]
    assert [p["condition"] for p in g] == ["none", "blur"]
    assert set(g[0]["models"]) == {"1a", "14a", "MoE", "e0", "e1", "e2", "e3"}
    assert set(g[0]["map_correlation"]) == {"e0_vs_14a", "e0_vs_e1", "e0_vs_e2", "e0_vs_e3", "1a_vs_14a"}
    assert abs(sum(g[0]["router_weights"].values()) - 1) < 1e-3
    # A rerun keeps the photos (every model, every run: the same ones)
    assert routing_figure.main([*args, "--seed", "5"]) == 0
    assert (out / "gradcam_photos.txt").read_text() == photos

    # Mixed-mode runs are refused
    ck = torch.load(runs / "exp20d_moe_s0/best.pt")
    ck["config"]["mode"] = "mixed"
    torch.save(ck, runs / "exp20d_moe_s0/best.pt")
    with pytest.raises(SystemExit, match="clean-mode models only"):
        routing_figure.main(args)


def routing_info_collapsed():
    from baselines.expert_check import routing_info

    return routing_info(np.zeros(40, int), ["blur", "dark"] * 20)


def test_routing_info_nmi():
    """NMI of the router's top-1 vs a label: 1 when one decides the other (whatever the numbering), ~0 when
    independent, the shuffles near 0; I / H(E) and a hand-made table."""
    from baselines.expert_check import nmi_from_table, routing_info, sanity_note

    flaws = np.array(["blur", "dark", "framing", "clean"] * 250)
    same = routing_info(np.repeat([[2, 0, 3, 1]], 250, 0).ravel(), flaws)      # a different expert per flaw
    assert same["nmi"] == 1 and same["share_explained"] == 1 and same["shuffled"]["p95"] < 0.02
    assert same["shuffled"]["p"] < 0.01 and same["table"]["blur"] == [0, 0, 250, 0]

    rng = np.random.default_rng(0)
    indep = routing_info(rng.integers(0, 4, 4000), rng.choice(["a", "b", "c"], 4000))
    assert indep["nmi"] < 0.01 and indep["shuffled"]["p"] > 0.01
    # A label with many values (200 classes) explains some routing by chance alone; above chance takes that out
    many = routing_info(rng.integers(0, 4, 2000), rng.integers(0, 200, 2000))
    assert many["n_labels"] == 200 and many["share_explained"] > 0.05 and many["share_above_chance"] < 0.03
    assert same["share_above_chance"] > 0.9 and many["shuffled"]["mi_bits_mean"] > 0

    # Two flaws to one expert each, two flaws shared by one expert: I = 1.5 bits, H(E) = 1.5, H(F) = 2.
    nmi, mi, h_e, h_f = nmi_from_table([[100, 0, 0, 0], [0, 100, 0, 0], [0, 0, 100, 100], [0, 0, 0, 0]])
    assert abs(mi - 1.5) < 1e-9 and abs(h_e - 1.5) < 1e-9 and abs(h_f - 2) < 1e-9 and abs(nmi - 1.5 / 1.75) < 1e-9
    assert nmi_from_table([[5, 0], [0, 0]])[0] == 0                            # one expert, one flaw: nothing to tell
    one = routing_info(np.zeros(1000, int), flaws)                             # collapsed router: NMI not defined
    assert one["experts_used"] == 1 and not one["defined"] and one["nmi"] == 0
    assert str(one["h_expert_bits"]) == "0.0" and same["experts_used"] == 4 and same["defined"]
    with pytest.raises(ValueError):
        routing_info([0, 1], ["a"])
    assert sanity_note({"moe_flaw_labels": True}).startswith("router trained on the flaw labels")
    assert "hard flaw routing" in sanity_note({"moe_flaw_routing": "hard"})
    assert sanity_note({"moe_flaw_routing": "off"}) is None
    assert "flaw teacher" in sanity_note({"moe_flaw_teacher": True}) and sanity_note({}) is None


def test_expert_check_blv_set_and_seed_agreement(root, monkeypatch):
    """With BLV rates: es_blv (the same flaws on every run) gets routing_info; two seeds of a row get each other's
    routing compared, the same model twice agreeing fully."""
    import torch

    from baselines import expert_check
    from baselines.moe import MoE

    monkeypatch.setattr(expert_check, "load_rates", lambda: RATES)
    torch.manual_seed(0)
    state = MoE(pretrained=False).state_dict()
    for s in (0, 1):
        run = root / f"runs/baselines/exp2d_moe_s{s}"
        run.mkdir(parents=True)
        torch.save({"model": "moe", "model_kwargs": {}, "state_dict": state,
                    "config": {"img_size": 64, "no_pretrained": True, "moe_flaw_teacher": s == 1}}, run / "best.pt")
    assert expert_check.main(["--rows", "2d", "--seed", "0", "1", "--device", "cpu", "--workers", "0",
                              "--batch-size", "8"]) == 0
    s0, s1 = (json.loads((root / f"runs/baselines/exp2d_moe_s{s}/expert_check/summary.json").read_text())
              for s in (0, 1))
    assert set(s0["routing_info"]) == {"holdout_damaged", "es_blv"}
    assert s0["routing_info"]["es_blv"] == s1["routing_info"]["es_blv"]          # fixed flaws, same model
    names = set(s0["routing_info"]["es_blv"]["table"])                           # clean, or flaws joined by +
    assert names == set(s0["sets"]["es_blv"]) - {"all"}
    assert all(f == "clean" or set(f.split("+")) <= set(RATES) for f in names)
    agree = s0["seed_agreement"]["exp2d_moe_s0 vs exp2d_moe_s1"]
    assert agree["holdout_damaged"]["nmi"] in (0, 1) and s0["seed_agreement"] == s1["seed_agreement"]
    assert all(r["table"] for r in agree.values())
    assert s0["routing_note"] is None and "flaw teacher" in s1["routing_note"]
    md = (root / "runs/baselines/exp2d_moe_s1/expert_check/summary.md").read_text()
    assert "**Sanity check:**" in md and "Do the seeds split the same way" in md


def test_expert_check_on_the_held_out_classes_and_vizwiz(root, monkeypatch):
    """--classes 55 --vizwiz (row unseen): only photos of the VizWiz classes, VizWiz photos for routing only (their
    flags as the flaw, unflagged ones left out), what the routing follows per set, written to expert_check_55/."""
    import torch

    from baselines import data, expert_check
    from baselines.data import es_rows, tiny_from_index
    from baselines.moe import MoE

    held = hold_out_one_class(monkeypatch, [data, expert_check])
    torch.manual_seed(0)
    run = root / "runs/baselines/expunseen_d_moe_s0"
    run.mkdir(parents=True)
    torch.save({"model": "moe", "model_kwargs": {}, "state_dict": MoE(pretrained=False).state_dict(),
                "config": {"img_size": 64, "no_pretrained": True, "classes": "no_vizwiz"}}, run / "best.pt")
    assert expert_check.main(["--run", str(run), "--classes", "55", "--vizwiz", "--device", "cpu", "--workers", "0",
                              "--batch-size", "8"]) == 0
    assert not (run / "expert_check").exists()                     # the default check is kept apart
    s = json.loads((run / "expert_check_55/summary.json").read_text())
    assert s["classes"] == "55" and s["trained_classes"] == "no_vizwiz" and "near 0 by design" in s["classes_note"]
    assert "vizwiz" not in s["sets"] and {"holdout_clean", "holdout_damaged", "es_tune"} <= set(s["sets"])
    _, hold = tiny_from_index()
    tune = es_rows("tune")
    assert s["sets"]["holdout_clean"]["all"]["n"] == sum(lab == held for _, lab in hold)
    assert s["sets"]["es_tune"]["all"]["n"] == int((tune.label == held).sum())   # the full ES-tune, held class only
    by = s["routing_by"]
    assert set(by["es_tune"]) == {"camera", "class"} and set(by["holdout_damaged"]) == {"flaw", "class"}
    assert set(by["vizwiz"]) == {"flaw", "class"} and by["es_tune"]["class"]["n_labels"] == 1
    assert by["vizwiz"]["flaw"]["n"] == 2 and set(by["vizwiz"]["flaw"]["table"]) == {"BLR", "none"}   # unflagged out
    assert by["vizwiz"]["class"]["n"] == 3 and s["routing_info"]["vizwiz"] == by["vizwiz"]["flaw"]
    assert all("/" in c for c in by["es_tune"]["camera"]["table"])   # capture/light/setting
    md = (run / "expert_check_55/summary.md").read_text()
    assert "on the 55 VizWiz classes" in md and "What does the routing follow?" in md and "**Note:**" in md
