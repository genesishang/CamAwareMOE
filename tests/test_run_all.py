"""run_all: the data check, the plan, and a tiny end-to-end batch on fake data."""

import torch

from camawaremoe.train import run_all

SYNTH = {"name": "fake_synth", "kind": "synthetic", "runs": ["synthetic/fake_synth"], "breakdowns": ["origin"]}
VIZWIZ = {"name": "vizwiz_cls", "kind": "vizwiz_cls", "images": "vizwiz/images",
          "ground_truth": "vizwiz/classification/ground_truth.json", "breakdowns": ["flaws"]}
MISSING = {"name": "not_generated", "kind": "synthetic", "runs": ["synthetic/not_generated"]}
MODEL = {"name": "resnet18", "pretrained": None, "head": "imagenet_rows", "input_size": 32, "resize": 36,
         "batch_size": 8, "optimizer": {"name": "sgd", "lr": 0.01, "backbone_lr_scale": 0.1, "momentum": 0.9,
                                        "weight_decay": 1.0e-4}}


def experiment(name, epochs, data=SYNTH, seeds=(0,)):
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
    assert run_all.main(["--check"]) == run_all.MISSING_DATA
    assert run_all.main(["--device", "cpu"]) == run_all.MISSING_DATA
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
    runs = fake_data["root"] / "runs"
    code = run_all.main(["--skip-missing", "--device", "cpu", "--limit-batches", "1", "--runs", str(runs),
                         "--out", str(out)])
    assert code == 0
    assert (runs / "asis/seed0/done").exists() and (runs / "ft/seed0/done").exists()
    assert not (runs / "gap").exists()
    text = out.read_text()
    assert "asis,vizwiz_cls" in text and "ft,fake_synth" in text
    log = (runs / "run_all.log").read_text()
    assert "Skipped (missing data): gap" in log and "VizWiz top-1" in log
    # A second batch skips the finished runs.
    assert run_all.main(["--skip-missing", "--device", "cpu", "--runs", str(runs), "--out", str(out)]) == 0
    assert "Already done" in (runs / "run_all.log").read_text()


def test_quick_checks_never_touch_the_real_runs_or_report(fake_data, monkeypatch):
    use(monkeypatch, experiment("asis", 0))
    assert run_all.main(["--device", "cpu", "--limit-batches", "1"]) == 0
    quick = fake_data["root"] / "runs_quick"
    assert (quick / "asis/seed0/done").exists() and (quick / "summary.csv").exists()
    assert not (fake_data["root"] / "runs").exists()


def test_a_failing_run_doesnt_end_the_batch(fake_data, monkeypatch):
    from camawaremoe.train import loop

    real_run = loop.run

    def flaky(cfg, *args, **kwargs):
        if cfg["experiment"] == "bad":
            raise OSError("image file is truncated")
        return real_run(cfg, *args, **kwargs)

    monkeypatch.setattr(loop, "run", flaky)
    use(monkeypatch, experiment("bad", 0), experiment("good", 0))
    out = fake_data["root"] / "summary.csv"
    assert run_all.main(["--device", "cpu", "--out", str(out)]) == 1   # not everything finished
    runs = fake_data["root"] / "runs"
    assert (runs / "good/seed0/done").exists() and out.exists()
    log = (runs / "run_all.log").read_text()
    assert "bad seed 0 failed: OSError" in log and "Not finished (re-run to resume): bad seed 0" in log


def test_force_deletes_and_redoes_only_the_chosen_experiments(fake_data, monkeypatch):
    use(monkeypatch, experiment("asis", 0))
    out = fake_data["root"] / "summary.csv"
    assert run_all.main(["--device", "cpu", "--out", str(out)]) == 0
    marker = fake_data["root"] / "runs/asis/seed0/metrics/vizwiz_cls.json"
    first = marker.stat().st_mtime_ns
    assert run_all.main(["--device", "cpu", "--out", str(out), "--force"]) == 0
    assert marker.stat().st_mtime_ns != first   # scored again from scratch


def test_finished_experiments_skip_the_data_check(fake_data, monkeypatch, capsys):
    use(monkeypatch, experiment("asis", 0))
    out = fake_data["root"] / "summary.csv"
    assert run_all.main(["--device", "cpu", "--out", str(out)]) == 0
    (fake_data["root"] / "vizwiz/classification/ground_truth.json").unlink()   # data gone since
    assert run_all.main(["--check"]) == 0
    assert "1 already finished" in capsys.readouterr().out


def test_unknown_experiment_names_are_refused():
    import pytest

    with pytest.raises(SystemExit, match="Unknown experiment.*r50_asis"):
        run_all.load_all(["r50_asiss"])


def test_order_names_real_experiments():
    available = {p.stem for p in run_all.EXPERIMENTS_DIR.glob("*.yaml")}
    assert set(run_all.ORDER) <= available   # a typo would silently move an experiment to the end


def test_one_seed_runs_only_the_baselines_and_ignores_others_missing_data(fake_data, monkeypatch, capsys):
    use(monkeypatch, experiment("asis", 0), experiment("ft", 1, MISSING, seeds=(0, 1, 2)))
    assert run_all.main(["--check"]) == run_all.MISSING_DATA           # ft's data is missing...
    assert run_all.main(["--one-seed", "--dry-run"]) == 0              # ...but the baselines don't need it
    assert "1 experiment(s), 1 run(s), in this order: asis" in capsys.readouterr().out


def test_one_seed_experiments_are_the_as_is_ones():
    one = [n for n, c in run_all.load_all().items() if len(c["seeds"]) == 1]
    assert one == ["r50_asis", "r152_asis", "mobilenet_asis"]
