"""A real (tiny) training run on CPU: fake images, an untrained ResNet-18 at 32 px, a few batches."""

import json
import math

import torch

from camawaremoe.models import build_model
from camawaremoe.train.loop import make_optimizer, make_scheduler, run

SYNTH = {"name": "fake_synth", "kind": "synthetic", "runs": ["synthetic/fake_synth"], "breakdowns": ["origin"]}
VIZWIZ = {"name": "vizwiz_cls", "kind": "vizwiz_cls", "images": "vizwiz/images",
          "ground_truth": "vizwiz/classification/ground_truth.json", "breakdowns": ["flaws"]}
MISSING = {"name": "missing", "kind": "synthetic", "runs": ["synthetic/not_generated"]}
CPU = torch.device("cpu")


def experiment(epochs, eval_sets):
    return {
        "experiment": "smoke", "seeds": [0],
        "model": {"name": "resnet18", "pretrained": None, "head": "imagenet_rows", "input_size": 32, "resize": 36,
                  "batch_size": 8, "optimizer": {"name": "sgd", "lr": 0.01, "backbone_lr_scale": 0.1,
                                                 "momentum": 0.9, "weight_decay": 1.0e-4}},
        "train": {"name": "tiny", "epochs": epochs, "warmup_epochs": 1, "label_smoothing": 0.1, "num_workers": 0},
        "data": SYNTH,
        "eval": eval_sets,
    }


def epochs_logged(run_dir):
    return [json.loads(line)["epoch"] for line in (run_dir / "train_log.jsonl").open()]


def test_train_then_evaluate(fake_data):
    run_dir = fake_data["root"] / "runs/smoke/seed0"
    run(experiment(1, [VIZWIZ, MISSING]), 0, run_dir, CPU, limit_batches=2, log=lambda s: None)
    assert epochs_logged(run_dir) == [1]
    assert (run_dir / "best.pt").exists() and (run_dir / "config.yaml").exists()
    vizwiz = json.loads((run_dir / "metrics/vizwiz_cls.json").read_text())
    assert vizwiz["train_data"] == "fake_synth" and vizwiz["n"] == 6 and "flaws=BLR" in vizwiz["breakdowns"]
    assert json.loads((run_dir / "metrics/fake_synth.json").read_text())["n"] > 0  # its own test split
    assert not (run_dir / "done").exists()  # "missing" wasn't scored, so a re-run will try again


def test_more_epochs_resume_and_a_finished_run_is_skipped(fake_data):
    run_dir = fake_data["root"] / "runs/smoke/seed0"
    run(experiment(1, [VIZWIZ]), 0, run_dir, CPU, limit_batches=1, log=lambda s: None)
    assert (run_dir / "done").exists()
    (run_dir / "done").unlink()
    logs = []
    run(experiment(2, [VIZWIZ]), 0, run_dir, CPU, limit_batches=1, log=logs.append)
    assert epochs_logged(run_dir) == [1, 2] and "Resuming after epoch 1" in logs
    run(experiment(2, [VIZWIZ]), 0, run_dir, CPU, limit_batches=1, log=logs.append)
    assert logs[-1].startswith("Already done")


def test_training_with_degraded_images(fake_data):
    from camawaremoe.utils.config import load_piece

    cfg = experiment(1, [])
    cfg["train"] = {**cfg["train"], "camera_sim": load_piece("sim", "phone_v2"),
                    "corruptions": load_piece("corrupt", "vizwiz_v1")}
    run_dir = fake_data["root"] / "runs/degraded/seed0"
    run(cfg, 0, run_dir, CPU, limit_batches=2, log=lambda s: None)
    assert epochs_logged(run_dir) == [1] and (run_dir / "done").exists()
    clean = json.loads((run_dir / "metrics/fake_synth.json").read_text())
    name = "fake_synth_degraded_phone_v2_vizwiz_v1"   # named after its damage, so recipes never share a name
    degraded = json.loads((run_dir / f"metrics/{name}.json").read_text())
    assert clean["n"] == degraded["n"] > 0 and degraded["dataset"] == name


def test_loss_over_covered_classes_leaves_the_other_head_rows_alone(fake_data):
    from camawaremoe.data.datasets import covered_classes, get_dataset
    from camawaremoe.data.transforms import build_transform
    from camawaremoe.train.loop import train_one_epoch

    es_val = {"name": "es_val", "kind": "imagenet_es", "root": "imagenet_es", "splits": ["es-val"],
              "modes": ["param_control", "auto_exposure"], "val_frac": 0.1, "test_frac": 0.0}
    cfg = experiment(1, [])
    model = build_model(cfg["model"])
    dataset = get_dataset(es_val, "train", build_transform(cfg["model"], train=True))
    covered = torch.tensor(covered_classes(dataset))
    before = model.fc.bias.detach().clone()  # the fake photos are flat colours, so only biases get a gradient
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    loss = train_one_epoch(model, loader, 2, loss_fn, optimizer, scheduler, CPU, covered)
    assert math.isfinite(loss)
    changed = model.fc.bias.detach() != before
    assert changed[covered].all() and changed.sum() == len(covered)  # only the covered rows learned


def test_training_on_the_mix_and_on_es_val_alone(fake_data):
    es_val = {"name": "es_val", "kind": "imagenet_es", "root": "imagenet_es", "splits": ["es-val"],
              "modes": ["param_control", "auto_exposure"], "val_frac": 0.1, "test_frac": 0.0,
              "loss_classes": "covered"}
    logs = []
    cfg = {**experiment(1, []), "experiment": "es_only", "data": es_val}
    run(cfg, 0, fake_data["root"] / "runs/es_only/seed0", CPU, limit_batches=1, log=logs.append)
    assert any("Loss over the 2 classes" in line for line in logs)
    assert any("no test images" in line for line in logs)
    assert (fake_data["root"] / "runs/es_only/seed0/done").exists()
    mix = {"name": "mix", "kind": "mix", "parts": [SYNTH, es_val], "breakdowns": ["origin"]}
    run({**experiment(1, []), "experiment": "mix", "data": mix}, 0, fake_data["root"] / "runs/mix/seed0", CPU,
        limit_batches=1, log=lambda s: None)
    assert json.loads((fake_data["root"] / "runs/mix/seed0/metrics/mix.json").read_text())["n"] > 0


def test_head_learns_faster_than_backbone():
    model = build_model({"name": "resnet18", "pretrained": None})
    backbone, head = make_optimizer(model, {"name": "adamw", "lr": 0.01, "backbone_lr_scale": 0.1,
                                            "weight_decay": 0.0}).param_groups
    assert head["lr"] == 0.01 and backbone["lr"] == 0.01 * 0.1 and len(head["params"]) == 2  # fc weight + bias


def test_schedule_warms_up_then_decays_to_zero():
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([p], lr=1.0)
    scheduler = make_scheduler(optimizer, total_steps=10, warmup_steps=2)
    lrs = []
    for _ in range(10):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == 0.5 and lrs[1] == 1.0 and lrs[-1] < 0.05


def test_a_changed_config_is_refused_not_resumed(fake_data):
    import pytest

    from camawaremoe.train.loop import ConfigChanged

    run_dir = fake_data["root"] / "runs/smoke/seed0"
    run(experiment(1, [VIZWIZ]), 0, run_dir, CPU, limit_batches=1, log=lambda s: None)
    changed = experiment(1, [VIZWIZ])
    changed["model"] = {**changed["model"], "optimizer": {**changed["model"]["optimizer"], "lr": 0.5}}
    with pytest.raises(ConfigChanged, match="model changed"):
        run(changed, 0, run_dir, CPU, limit_batches=1, log=lambda s: None)
    assert "lr: 0.01" in (run_dir / "config.yaml").read_text()   # the record of what ran is kept
    # More epochs and other test sets are fine: they don't change what was trained.
    run(experiment(2, [VIZWIZ, SYNTH]), 0, run_dir, CPU, limit_batches=1, log=lambda s: None)
    assert epochs_logged(run_dir) == [1, 2]


def test_a_finished_run_is_scored_on_a_new_test_set_without_retraining(fake_data):
    run_dir = fake_data["root"] / "runs/smoke/seed0"
    run(experiment(0, [VIZWIZ]), 0, run_dir, CPU, log=lambda s: None)
    assert (run_dir / "done").exists()
    logs = []
    run(experiment(0, [VIZWIZ, SYNTH]), 0, run_dir, CPU, log=logs.append)
    assert (run_dir / "metrics/fake_synth.json").exists() and (run_dir / "done").exists()
    assert not any(line.startswith("Already done") for line in logs)


def test_the_best_epoch_is_kept(fake_data, monkeypatch):
    from camawaremoe.train import loop

    scores = iter([0.5, 0.3])
    monkeypatch.setattr(loop, "validate", lambda *a, **k: next(scores))
    run_dir = fake_data["root"] / "runs/smoke/seed0"
    run_dir.mkdir(parents=True)
    cfg = experiment(2, [VIZWIZ])
    model = build_model(cfg["model"])
    loop.fit(model, cfg, run_dir, CPU, 1, lambda s: None)
    best = torch.load(run_dir / "best.pt")
    last = torch.load(run_dir / "last.pt")
    assert last["epoch"] == 2 and last["best"] == 0.5
    assert not torch.equal(best["fc.bias"], last["model"]["fc.bias"])   # epoch 1's weights, not epoch 2's
    assert torch.equal(model.fc.bias, best["fc.bias"])                  # and the model is left at them


def test_camera_sim_only_recipe_trains(fake_data):
    from camawaremoe.utils.config import load_piece

    cfg = experiment(1, [])
    cfg["train"] = {**cfg["train"], "camera_sim": load_piece("sim", "phone_v2")}
    run_dir = fake_data["root"] / "runs/camsim/seed0"
    run(cfg, 0, run_dir, CPU, limit_batches=1, log=lambda s: None)
    assert (run_dir / "metrics/fake_synth_degraded_phone_v2.json").exists() and (run_dir / "done").exists()

