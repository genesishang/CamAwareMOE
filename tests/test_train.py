"""A real (tiny) training run on CPU: fake images, an untrained ResNet-18 at 32 px, a few batches."""

import json

import torch

from camawaremoe.models import build_model
from camawaremoe.train.loop import make_optimizer, make_scheduler, run

T2I = {"name": "fake_t2i", "kind": "synthetic", "runs": ["synthetic/fake_t2i"], "breakdowns": ["origin"]}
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
        "data": T2I,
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
    assert vizwiz["train_data"] == "fake_t2i" and vizwiz["n"] == 6 and "flaws=BLR" in vizwiz["breakdowns"]
    assert json.loads((run_dir / "metrics/fake_t2i.json").read_text())["n"] > 0  # its own test split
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
