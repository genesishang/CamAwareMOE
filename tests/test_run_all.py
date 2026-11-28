"""run_all: the data check, the plan, and a tiny end-to-end batch on fake data."""

import torch

from camawaremoe.train import run_all

T2I = {"name": "fake_t2i", "kind": "synthetic", "runs": ["synthetic/fake_t2i"], "breakdowns": ["origin"]}
VIZWIZ = {"name": "vizwiz_cls", "kind": "vizwiz_cls", "images": "vizwiz/images",
          "ground_truth": "vizwiz/classification/ground_truth.json", "breakdowns": ["flaws"]}
MISSING = {"name": "not_generated", "kind": "synthetic", "runs": ["synthetic/not_generated"]}
MODEL = {"name": "resnet18", "pretrained": None, "head": "imagenet_rows", "input_size": 32, "resize": 36,
         "batch_size": 8, "optimizer": {"name": "sgd", "lr": 0.01, "backbone_lr_scale": 0.1, "momentum": 0.9,
                                        "weight_decay": 1.0e-4}}


def experiment(name, epochs, data=T2I, seeds=(0,)):
    return {"experiment": name, "seeds": list(seeds), "model": MODEL,
            "train": {"name": "tiny" if epochs else "none", "epochs": epochs, "warmup_epochs": 1,
                      "label_smoothing": 0.1, "num_workers": 0},
            "data": data if epochs else None, "eval": [VIZWIZ]}


def use(monkeypatch, *cfgs):
    monkeypatch.setattr(run_all, "load_all", lambda names=None: {c["experiment"]: c for c in cfgs})


def test_real_experiments_load_in_order():
    names = list(run_all.load_all())
    assert names[:3] == ["r50_asis", "r152_asis", "mobilenet_asis"]
    assert names.index("r50_ft_i2i") < names.index("r50_ft_i2i_camsim") < names.index("r50_ft_es")


def test_check_names_missing_data_once(fake_data):
    lines = []
    report = run_all.check_data({"ok": experiment("ok", 1), "gap": experiment("gap", 1, MISSING)}, lines.append)
    assert report == {"ok": [], "gap": ["not_generated"]}
    assert sum("not_generated:" in line for line in lines) == 1  # explained once, not per split


def test_check_only_and_missing_data_stop_before_training(fake_data, monkeypatch):
    use(monkeypatch, experiment("ok", 1), experiment("gap", 1, MISSING))
    assert run_all.main(["--check"]) == 1
    assert run_all.main(["--device", "cpu"]) == 1
    assert not (fake_data["root"] / "runs/ok").exists()  # nothing trained


def test_dry_run_shows_the_plan(fake_data, monkeypatch, capsys):
    use(monkeypatch, experiment("asis", 0), experiment("ft", 1, seeds=(0, 1)))
    assert run_all.main(["--dry-run"]) == 0
    assert "2 experiment(s), 3 run(s), in this order: asis, ft" in capsys.readouterr().out
    assert not (fake_data["root"] / "runs/asis").exists()


def test_skip_missing_runs_the_rest_and_writes_the_report(fake_data, monkeypatch):
    torch.manual_seed(0)
    use(monkeypatch, experiment("asis", 0), experiment("ft", 1), experiment("gap", 1, MISSING))
    out = fake_data["root"] / "summary.csv"
    code = run_all.main(["--skip-missing", "--device", "cpu", "--limit-batches", "1", "--out", str(out)])
    assert code == 0
    runs = fake_data["root"] / "runs"
    assert (runs / "asis/seed0/done").exists() and (runs / "ft/seed0/done").exists()
    assert not (runs / "gap").exists()
    text = out.read_text()
    assert "asis,vizwiz_cls" in text and "ft,fake_t2i" in text
    log = (runs / "run_all.log").read_text()
    assert "Skipped (missing data): gap" in log and "VizWiz top-1" in log
    # A second batch skips the finished runs.
    assert run_all.main(["--skip-missing", "--device", "cpu", "--out", str(out)]) == 0
    assert "Already done" in (runs / "run_all.log").read_text()
