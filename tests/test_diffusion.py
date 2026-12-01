"""generation.diffusion (the diffusion versions of the GANs), the Tiny-class sets and generation.label_check, on
tiny fake data and tiny random models, on the CPU: index -> train a few steps -> checks -> generate -> read back."""

import csv
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from camawaremoe.utils.io import read_jsonl
from generation.gan.common import load_gan_config
from test_baselines import LABEL, WNIDS, base_root, img, root  # noqa: F401 (fixtures)


@pytest.fixture
def diff_root(root):  # noqa: F811 (the imported fixture)
    """The baselines' fake data root (with its index), plus what the GAN steps need: Tiny ImageNet's words.txt,
    20 more VizWiz photos for the VizWiz pool, and VizWiz-Classification's list of test photos."""
    (root / "tiny_imagenet/words.txt").write_text("".join(f"{w}\tthing {i}, other name\n" for i, w in enumerate(WNIDS)))
    for i in range(20):
        split = ("train", "val")[i % 2]
        img(root / "vizwiz/images" / split / f"VizWiz_{split}_{100 + i:08d}.jpg", 500 + i, size=40)
    tests = sorted(json.loads((root / "vizwiz/classification/ground_truth.json").read_text()))
    (root / "vizwiz/classification/annotations.json").write_text(json.dumps({"images": tests}))
    return root


def small_config(tmp_path, name, **generate):
    cfg = load_gan_config(f"configs/generate/{name}.yaml")
    cfg["generate"].update({"per_class": 2, "batch_size": 4, **generate})
    cfg["realism"].update(n=8, res=32, epochs=1)
    if name == "diff_es":
        cfg["model"].update(channels=[32, 64], attention=[False, True], layers_per_block=1)
        cfg["train"].update(res=32, batch_size=2, epochs=1, snapshot_every=1, sample_every=1, num_workers=0)
        cfg["generate"]["steps"] = 2
    else:
        cfg["model"]["base"] = "tiny-random"
        cfg["train"].update(res=32, batch_size=2, steps=3, sample_every=2, save_every=2, num_workers=0,
                            gradient_checkpointing=False)
        cfg["generate"].update(steps=4, strength=0.5, guidance=2.0, sd_res=32, res=32)
        cfg["data"]["vizwiz"]["tune_frac"] = 0.4
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path), cfg


def set_dir(data_root, name):
    """A set's folder: inside the folder of the model that made it, e.g. synthetic/diff_es/diff_es_pc2_p0."""
    return data_root / "synthetic" / name.split("_pc")[0] / name


def genesis_part(df, per_class, part):
    """Genesis's lines in camera-moe/gan/generate.py, verbatim."""
    df = df.sample(frac=1, random_state=0)
    k = df.groupby("wnid").cumcount()
    df = df[(k >= part * per_class) & (k < (part + 1) * per_class)]
    return df.sort_values("path").reset_index(drop=True)


def test_tiny_parts_are_genesis_parts(diff_root, tmp_path):
    from baselines.data import read_index
    from generation.gan.generate import sources, tiny_part

    train = read_index("tiny_imagenet")
    train = train[train.role == "train"].reset_index(drop=True)
    parts = [set(tiny_part(train, 5, k).path) for k in range(3)]
    assert parts == [set(genesis_part(train, 5, k).path) for k in range(3)]
    assert all(len(p) == 15 for p in parts) and not (parts[0] & parts[1] | parts[0] & parts[2] | parts[1] & parts[2])

    _, cfg = small_config(tmp_path, "diff_es", per_class=5, part=1)
    got = sources(cfg)
    assert {s["path"] for s in got} == parts[1]
    assert {s["name"] for s in got} == {f"thing {i}" for i in range(3)}
    held = set(read_index("tiny_imagenet").query("role == 'tune'").path)
    assert not {s["path"] for s in got} & held                       # never a held-out Tiny image


def test_index_takes_es_roles_from_the_baselines_index(diff_root, tmp_path):
    from baselines.data import read_index
    from generation.gan import index

    path, cfg = small_config(tmp_path, "diff_es")
    index.main(["--config", path, "--workers", "1"])
    pairs = read_jsonl(diff_root / cfg["output_dir"] / "index/es_pairs.jsonl")
    es = read_index("imagenet_es")
    role = {s.rsplit(".", 1)[0]: r for s, r in zip(es.scene_id, es.role, strict=True)}
    assert len(pairs) == 45 and all(p["role"] == role[p["source_image"]] for p in pairs)
    assert {p["role"] for p in pairs} == {"train", "tune"}


def test_diff_es_end_to_end(diff_root, tmp_path):
    from baselines.data import load_extra
    from generation import label_check
    from generation.gan import evaluate, extra_checks, generate, index, plot_settings, realism, train
    from generation.gan import settings as S

    path, cfg = small_config(tmp_path, "diff_es")
    index.main(["--config", path, "--workers", "1"])
    train.main(["--config", path, "--max-steps", "3", "--device", "cpu"])
    run = diff_root / cfg["output_dir"]
    made = {p.name for p in (run / "model").iterdir()}
    assert {"last.pt", "G_epoch01.pt", "sample_000001.png", "train_done.json"} <= made
    from generation.gan.common import model_state
    assert model_state(cfg) == "done"
    assert model_state({**cfg, "data": {**cfg["data"], "es_split": "hash"}}) == "changed"   # trained on other scenes

    # GAN 1's checks run on it unchanged.
    evaluate.main(["--config", path, "--workers", "0", "--device", "cpu"])
    extra_checks.main(["--config", path, "--n", "4", "--workers", "0", "--device", "cpu"])
    plot_settings.main(["--config", path])
    assert (run / "model/eval_per_setting.csv").exists() and (run / "model/settings_scatter.png").exists()
    assert json.loads((run / "model/extra_checks.json").read_text())["tune_over_train_l1"] > 0

    # Part 0 with manual settings, part 1 auto-exposure: Tiny labels, the hand-off CSV, disjoint photos.
    generate.main(["--config", path, "--device", "cpu"])
    generate.main(["--config", path, "--device", "cpu", "--part", "1", "--settings", "auto"])
    p0, p1 = set_dir(diff_root, "diff_es_pc2_p0"), set_dir(diff_root, "diff_es_pc2_p1")
    m0, m1 = read_jsonl(p0 / "metadata.jsonl"), read_jsonl(p1 / "metadata.jsonl")
    assert len(m0) == len(m1) == 6
    assert all(r["camera"]["mode"] == "param_control" and r["camera"]["iso"] in S.grid()["iso"] for r in m0)
    assert all(r["camera"]["mode"] == "auto_exposure" for r in m1)
    assert not {r["source_id"] for r in m0} & {r["source_id"] for r in m1}
    assert {r["label"] for r in m0} == set(LABEL.values()) and all(LABEL[r["wnid"]] == r["label"] for r in m0)
    with open(p0 / "index_train.csv") as f:
        handoff = list(csv.DictReader(f))
    assert list(handoff[0]) == ["path", "wnid", "label", "role", "source", "has_settings", "capture", "light", "iso",
                                "shutter", "aperture"]
    assert {r["capture"] for r in handoff} == {"manual"} and {r["source"] for r in handoff} == {"diff_es"}
    assert all((diff_root / r["path"]).exists() for r in handoff)

    realism.main(["--config", path, "--workers", "0", "--device", "cpu"])
    assert json.loads((p0 / "realism.json").read_text())["history"]
    label_check.main(["--set", str(p0), "--workers", "0", "--device", "cpu", "--no-download"])
    checked = json.loads((p0 / "label_check.json").read_text())
    assert checked["generated"]["n"] == 6 and "clean_sources" in checked and (p0 / "spot_check.png").exists()

    # The baselines take the folder and the CSV alike.
    [(_, from_folder)] = load_extra([str(p0)])
    [(_, from_csv)] = load_extra([str(p0 / "index_train.csv")])
    assert sorted(map(str, from_folder)) == sorted(map(str, from_csv)) and len(from_folder) == 6


def test_diff_vizwiz_end_to_end(diff_root, tmp_path):
    from generation import label_check
    from generation.diffusion import sweep
    from generation.gan import evaluate, generate, index, realism, train

    path, cfg = small_config(tmp_path, "diff_vizwiz")
    index.main(["--config", path, "--workers", "1"])
    pool = read_jsonl(diff_root / cfg["output_dir"] / "index/vizwiz_pool.jsonl")
    assert pool and not any("VizWiz_train_00000000" in r["path"] for r in pool)   # a test photo
    train.main(["--config", path, "--device", "cpu"])
    run = diff_root / cfg["output_dir"]
    ck = __import__("torch").load(run / "model/last.pt")
    assert ck["rank"] == 16 and ck["lora"] and all("lora" in k for k in ck["lora"])
    assert (run / "model/sample_000002.png").exists()
    with pytest.raises(SystemExit, match="camera modes"):
        evaluate.main(["--config", path, "--device", "cpu"])

    sweep.main(["--config", path, "--n", "3", "--strengths", "0.3,0.6", "--device", "cpu"])
    assert (run / "model/strength_sweep.png").exists()
    generate.main(["--config", path, "--device", "cpu"])
    out = set_dir(diff_root, "diff_vizwiz_pc2_p2")
    rows = read_jsonl(out / "metadata.jsonl")
    assert len(rows) == 6 and all("camera" not in r for r in rows)
    pixels = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(out / rows[0]["file"]))
    assert pixels.shape == (32, 32, 3)
    handoff = pd.read_csv(out / "index_train.csv")
    assert set(handoff.source) == {"diff_vizwiz"} and not handoff.has_settings.any()
    realism.main(["--config", path, "--workers", "0", "--device", "cpu"])
    label_check.main(["--set", str(out), "--workers", "0", "--device", "cpu", "--no-download"])
    assert (out / "label_check.json").exists()


def test_gans_make_the_same_sets_as_the_diffusion_versions(diff_root, tmp_path):
    """GAN 1 and GAN 2 generate Genesis's way, like diff_es and diff_vizwiz: the same parts of the same Tiny photos,
    Tiny labels, the hand-off CSV with his source names."""
    from generation.gan import generate, index, train
    from generation.gan.generate import sources

    def gan_config(name, **gen):
        cfg = load_gan_config(f"configs/generate/{name}.yaml")
        cfg["train"].update(res=32, batch_size=2, num_workers=0, sample_every=1)
        cfg["generate"].update({"per_class": 2, "batch_size": 4, **gen})
        if "vizwiz" in cfg["data"]:
            cfg["data"]["vizwiz"]["tune_frac"] = 0.4
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return str(path)

    made = {}
    for name, flags in (("gan_es_v2", ["--part", "1", "--settings", "auto"]), ("cyclegan_vizwiz", [])):
        path = gan_config(name)
        index.main(["--config", path, "--workers", "1"])
        train.main(["--config", path, "--max-steps", "1", "--device", "cpu"])
        generate.main(["--config", path, "--device", "cpu", *flags])
    for diff, gan, source in (("diff_es_pc2_p1", "gan_es_v2_pc2_p1", "gan_es"),
                              ("diff_vizwiz_pc2_p2", "cyclegan_vizwiz_v1_pc2_p2", "gan_vizwiz")):
        rows = read_jsonl(set_dir(diff_root, gan) / "metadata.jsonl")
        assert len(rows) == 6 and {r["label"] for r in rows} == set(LABEL.values())
        handoff = pd.read_csv(set_dir(diff_root, gan) / "index_train.csv")
        assert set(handoff.source) == {source}
        _, cfg = small_config(tmp_path, diff.split("_pc")[0], part=int(diff[-1]))
        made[gan] = {r["source_id"] for r in rows}
        assert made[gan] == {f"tiny:{s['stem']}" for s in sources(cfg)}       # the diffusion set's photos
    gan1 = read_jsonl(set_dir(diff_root, "gan_es_v2_pc2_p1") / "metadata.jsonl")
    assert {r["camera"]["mode"] for r in gan1} == {"auto_exposure"}
    assert not made["gan_es_v2_pc2_p1"] & made["cyclegan_vizwiz_v1_pc2_p2"]  # parts never share a photo


def test_diffusion_configs_load():
    es, vz = load_gan_config("configs/generate/diff_es.yaml"), load_gan_config("configs/generate/diff_vizwiz.yaml")
    assert (es["generate"]["part"], vz["generate"]["part"]) == (0, 2) and es["data"]["es_split"] == "index"
    assert es["generate"]["classes"] == vz["generate"]["classes"] == "tiny"
    gan = load_gan_config("configs/generate/gan_es_v2.yaml")
    for key in ("res", "include_auto", "auto_weight"):                # the same data as GAN 1
        assert es["train"][key] == gan["train"][key]


def test_pipeline_script_trains_once_and_makes_every_set(diff_root, tmp_path):
    """scripts/gan_pipeline.sh on diff_es: index, train, the checks, then both of the config's sets."""
    import os
    import subprocess
    import sys

    from camawaremoe.utils.paths import REPO_ROOT

    path, cfg = small_config(tmp_path, "diff_es")
    cfg["train"]["snapshot_every"] = 0          # fewer steps to start: each one is a new Python process
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    env = {**os.environ, "CAMAWAREMOE_DATA_ROOT": str(diff_root), "PY": sys.executable,
           "LABEL_CHECK_FLAGS": "--no-download --workers 0 --device cpu"}
    r = subprocess.run(["bash", "scripts/gan_pipeline.sh", path], cwd=REPO_ROOT, env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for part, mode in ((0, "param_control"), (1, "auto_exposure")):
        out = set_dir(diff_root, f"diff_es_pc2_p{part}")
        assert {row["camera"]["mode"] for row in read_jsonl(out / "metadata.jsonl")} == {mode}
        assert (out / "label_check.json").exists() and (out / "realism.json").exists()
    assert r.stdout.count("== train ==") == 1 and r.stdout.count("== label_check ==") == 2

    # Run again (e.g. Start all): nothing to train, no check to redo, no image to make.
    again = subprocess.run(["bash", "scripts/gan_pipeline.sh", path], cwd=REPO_ROOT, env=env, capture_output=True,
                           text=True, timeout=600)
    assert again.returncode == 0, again.stdout[-3000:] + again.stderr[-3000:]
    out = again.stdout
    assert "already trained, skipping" in out and "== train" not in out.replace("== train: already", "")
    for name in ("check_pairs", "evaluate", "extra_checks", "plot_settings"):
        assert f"== {name}" in out and f"== {name} ==" not in out, name          # announced as skipped, not run
    assert "already done (model/eval_per_setting.csv)" in out
    assert "0 to make" in out


def test_micro_batches_give_the_gradients_of_the_whole_batch():
    from generation.diffusion.camera import CondUNet, accumulate, noise_schedule
    from generation.gan.amp import Precision

    torch = __import__("torch")
    net = CondUNet(16, [32, 64], 1, [False, True])
    sched, prec = noise_schedule({}), Precision(torch.device("cpu"))
    scaler = prec.scaler()
    clean, real, m = torch.randn(8, 3, 16, 16), torch.randn(8, 3, 16, 16), torch.randn(8, 6)
    grads = []
    for micro in (8, 2):
        net.zero_grad()
        torch.manual_seed(0)
        loss = accumulate(net, sched, prec, scaler, clean, real, m, micro)
        grads.append((loss, [p.grad.clone() for p in net.parameters() if p.grad is not None]))
    (l8, g8), (l2, g2) = grads
    assert abs(l8 - l2) < 1e-5 and len(g8) == len(g2)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g8, g2, strict=True))


def test_micro_batch_isnt_part_of_the_model_settings():
    from generation.gan.common import train_settings

    cfg = load_gan_config("configs/generate/diff_es.yaml")
    assert cfg["train"]["micro_batch"] == 16 and cfg["train"]["batch_size"] == 64
    other = {**cfg, "train": {**cfg["train"], "micro_batch": 4}}
    assert train_settings(cfg) == train_settings(other)


def _genesis_set(folder, rows, source, manual=None):
    """One of Genesis's GAN set folders: <wnid>/<stem>[_v0].jpg + index_train.csv in his columns."""
    camera = manual is not None
    base = ["path", "wnid", "label", "role", "source"]
    cols = base + (["has_settings", "capture", "light", "iso", "shutter", "aperture"] if camera
                   else ["capture", "has_settings"])
    out = []
    for i, r in enumerate(rows.itertuples()):
        stem = r.path.rsplit("/", 1)[1].rsplit(".", 1)[0]
        name = f"{stem}_v0.jpg" if camera else f"{stem}.jpg"
        img(folder / r.wnid / name, 900 + i)
        row = {"path": f"data/{folder.name}/{r.wnid}/{name}", "wnid": r.wnid, "label": r.label, "role": "train",
               "source": source, "has_settings": bool(manual), "capture": "vizwiz_style"}
        if camera:
            row.update(capture="manual" if manual else "auto", light="l5" if i % 2 else "l1",
                       iso=800 if manual else "", shutter=0.05 if manual else "", aperture=13.0 if manual else "")
        out.append(row)
    with open(folder / "index_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)


def test_import_genesis_sets_replaces_ours(diff_root, tmp_path):
    from baselines.data import read_index
    from generation.gan import generate
    from generation.gan.import_sets import import_set

    train = read_index("tiny_imagenet")
    train = train[train.role == "train"].reset_index(drop=True)
    train["path"] = [p.replace(str(diff_root) + "/", "") for p in train.path]
    his = tmp_path / "his"
    _genesis_set(his / "synth_es_manual", genesis_part(train, 3, 0), "gan_es", manual=True)
    _genesis_set(his / "synth_es_auto", genesis_part(train, 3, 1), "gan_es", manual=False)
    _genesis_set(his / "synth_vizwiz", genesis_part(train, 3, 2), "gan_vizwiz")
    gan1, gan2 = "configs/generate/gan_es_v2.yaml", "configs/generate/cyclegan_vizwiz.yaml"

    # A set of ours is already there: kept as <set>_ours.
    p0 = set_dir(diff_root, "gan_es_v2_pc3_p0")
    img(p0 / "images/x/ours_v0.jpg", 1)
    (p0 / "metadata.jsonl").write_text("{}\n")

    # The wrong photos (part 1's as part 0) or the wrong cameras: refused, nothing replaced.
    with pytest.raises(SystemExit, match="not the same photos"):
        import_set(his / "synth_es_auto", gan1, 0, "auto", per_class=3)
    with pytest.raises(SystemExit, match="capture"):
        import_set(his / "synth_es_auto", gan1, 0, "grid", per_class=3)
    with pytest.raises(SystemExit, match="source"):
        import_set(his / "synth_vizwiz", gan1, 2, "grid", per_class=3)
    assert (p0 / "images/x/ours_v0.jpg").exists() and not (p0 / "imported.json").exists()

    for name, cfg, part, settings in (("synth_es_manual", gan1, 0, "grid"), ("synth_es_auto", gan1, 1, "auto"),
                                      ("synth_vizwiz", gan2, 2, None)):
        dest = import_set(his / name, cfg, part, settings, per_class=3)
        expect = genesis_part(train, 3, part)
        rows = read_jsonl(dest / "metadata.jsonl")
        assert len(rows) == 9 and all((dest / r["file"]).exists() for r in rows)
        assert {r["source_id"] for r in rows} == {"tiny:" + p.rsplit("/", 1)[1][:-5] for p in expect.path}
        assert all(r["file"] == f"images/{r['wnid']}/{r['id']}.jpg" and r["id"].endswith("_v0") for r in rows)
        index = pd.read_csv(dest / "index_train.csv")
        assert len(index) == 9 and all((diff_root / p).exists() for p in index.path)    # paths for this data root
        assert set(index.source) == {"gan_vizwiz" if name == "synth_vizwiz" else "gan_es"}
        assert json.loads((dest / "imported.json").read_text())["folder"] == name

    manual = read_jsonl(set_dir(diff_root, "gan_es_v2_pc3_p0") / "metadata.jsonl")
    assert {(r["camera"]["mode"], r["camera"]["iso"], r["camera"]["shutter_s"]) for r in manual} == {
        ("param_control", 800, 0.05)}
    auto = read_jsonl(set_dir(diff_root, "gan_es_v2_pc3_p1") / "metadata.jsonl")
    assert {r["camera"]["mode"] for r in auto} == {"auto_exposure"} and {r["camera"]["iso"] for r in auto} == {None}
    viz = pd.read_csv(set_dir(diff_root, "cyclegan_vizwiz_v1_pc3_p2") / "index_train.csv")
    assert set(viz.capture) == {"vizwiz_style"}                             # his values kept
    assert (set_dir(diff_root, "gan_es_v2_pc3_p0_ours") / "images/x/ours_v0.jpg").exists()

    # generate leaves an imported set alone, even with --force (no model needed: it stops before loading one).
    before = (p0 / "metadata.jsonl").read_text()
    generate.main(["--config", gan1, "--per-class", "3", "--part", "0", "--settings", "grid", "--force"])
    assert (p0 / "metadata.jsonl").read_text() == before
    # Already imported: skipped; --force imports again (ours stay kept).
    import_set(his / "synth_es_manual", gan1, 0, "grid", per_class=3)
    import_set(his / "synth_es_manual", gan1, 0, "grid", per_class=3, force=True)
    assert (set_dir(diff_root, "gan_es_v2_pc3_p0_ours") / "metadata.jsonl").read_text() == "{}\n"
