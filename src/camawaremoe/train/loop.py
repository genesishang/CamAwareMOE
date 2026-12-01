"""One seed of an experiment: fine-tune the model (unless train: none), then score it.

Everything goes to the run folder, <data root>/runs/<experiment>/seed<k>/:

    config.yaml        the experiment as run (all pieces merged)
    train_log.jsonl    one line per epoch: loss, val top-1, learning rate, time
    last.pt            model + optimizer state after the latest epoch (to resume)
    best.pt            model weights from the epoch with the best synthetic-val top-1 (degraded val
                       when the recipe degrades images)
    metrics/<dataset>.json   (a degrading recipe also writes metrics/<data>_degraded_<pieces>.json)
    done               written once every eval dataset is scored

A run is skipped only when it is finished: done, trained for every configured epoch, and a metrics
file for every dataset it should score (so a run finished before a new test set existed gets scored
on it without retraining, and raising epochs continues it).
A run folder whose config.yaml differs from the experiment as configured now is refused, not
resumed (ConfigChanged): changing epochs, num_workers or the test sets is allowed, anything else
needs a new experiment name or --force.
"""

import json
import math
import random
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ..data.datasets import covered_classes, get_dataset
from ..data.transforms import build_degraded_eval, build_transform, degrades
from ..eval.evaluate import evaluate, predict_top5, score
from ..models import build_model
from ..utils.device import autocast
from ..utils.paths import REPO_ROOT


class ConfigChanged(ValueError):
    """The run folder was made with different settings than the experiment has now."""


# Settings that may change between a run and its resume without changing what it trains: more
# epochs continue the run, workers only change speed, and test sets are scored after training.
RESUMABLE = {("train", "epochs"), ("train", "num_workers")}


def comparable(cfg):
    """The config without the settings a resume may change, as plain data (YAML round trip)."""
    plain = yaml.safe_load(yaml.safe_dump(cfg))
    plain.pop("eval", None)
    for section, key in RESUMABLE:
        (plain.get(section) or {}).pop(key, None)
    return plain


def check_config(cfg, seed, run_dir):
    """Raise ConfigChanged if run_dir holds a run of different settings."""
    path = run_dir / "config.yaml"
    if not path.exists():
        return
    old, new = comparable(yaml.safe_load(path.read_text())), comparable({**cfg, "seed": seed})
    if old != new:
        changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise ConfigChanged(f"{run_dir} was run with different settings ({', '.join(changed)} changed). "
                            "Use a new experiment name, or --force to delete this run and start over.")


def finished(cfg, run_dir):
    """Done, trained for every configured epoch (more epochs may have been added since), and every
    dataset the run should score has a metrics file."""
    if not (run_dir / "done").exists():
        return False
    log = run_dir / "train_log.jsonl"
    epochs = len(log.read_text().splitlines()) if log.exists() else 0
    return epochs >= cfg["train"]["epochs"] and all(
        (run_dir / "metrics" / f"{name}.json").exists() for name in scored_names(cfg))


def run(cfg, seed, run_dir, device, limit_batches=None, log=print):
    check_config(cfg, seed, run_dir)
    if finished(cfg, run_dir):
        log(f"Already done: {run_dir} (use --force to redo it)")
        return
    (run_dir / "done").unlink(missing_ok=True)   # done before a new test set existed: score it now
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": seed}, sort_keys=False))
    set_seed(seed)

    model = build_model(cfg["model"]).to(device)
    if cfg["train"]["epochs"] > 0:
        fit(model, cfg, run_dir, device, limit_batches, log)
    if evaluate_all(model, cfg, seed, run_dir, device, log):
        (run_dir / "done").touch()


# --- training ---------------------------------------------------------------------------------

def fit(model, cfg, run_dir, device, limit_batches, log):
    """Train for cfg["train"]["epochs"], resuming from last.pt; leaves the model at its best epoch.
    The best epoch is picked on the training data's val split (synthetic val, plus es-val's 10% when
    ImageNet-ES is in the data)."""
    model_cfg, train_cfg = cfg["model"], cfg["train"]
    epochs, batch_size, workers = train_cfg["epochs"], model_cfg["batch_size"], train_cfg["num_workers"]

    train_set = get_dataset(cfg["data"], "train", build_transform(model_cfg, train=True, degrade=train_cfg))
    # With a degrading recipe the best epoch is picked on degraded val, damaged the same way every epoch.
    val_transform = (build_degraded_eval(model_cfg, train_cfg) if degrades(train_cfg)
                     else build_transform(model_cfg, train=False))
    val_set = get_dataset(cfg["data"], "val", val_transform)
    log(f"Training on {cfg['data']['name']}: {len(train_set)} train, {len(val_set)} val images")
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True)
    steps = min(len(loader), limit_batches or len(loader))

    optimizer = make_optimizer(model, model_cfg["optimizer"])
    scheduler = make_scheduler(optimizer, epochs * steps, round(train_cfg["warmup_epochs"] * steps))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=train_cfg["label_smoothing"])
    covered = None
    if cfg["data"].get("loss_classes") == "covered":
        covered = torch.tensor(covered_classes(train_set), device=device)
        log(f"Loss over the {len(covered)} classes the training data covers (validation still scores all)")
    done_epochs, best = load_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, device)
    if done_epochs:
        log(f"Resuming after epoch {done_epochs}")

    for epoch in range(done_epochs + 1, epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, loader, steps, loss_fn, optimizer, scheduler, device, covered)
        val_top1 = validate(model, val_set, device, batch_size, workers)
        log_epoch(run_dir, log, epoch, epochs, loss, val_top1, scheduler.get_last_lr()[-1], time.time() - start)
        if val_top1 >= best:
            best = val_top1
            torch.save(model.state_dict(), run_dir / "best.pt")
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, best)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))


def train_one_epoch(model, loader, steps, loss_fn, optimizer, scheduler, device, covered=None):
    """Returns the mean training loss. covered: class indices the loss is limited to (None = all).
    The other classes' scores are left out of the loss, not set to -inf, so label smoothing stays
    finite and their head rows get no gradient from the loss (weight decay still shrinks them
    slightly, under 1% over a 10-epoch run)."""
    model.train()
    remap = None
    if covered is not None:
        remap = torch.full((int(covered.max()) + 1,), -1, dtype=torch.long, device=device)
        remap[covered] = torch.arange(len(covered), device=device)
    total, count = 0.0, 0
    for step, (images, targets, *_) in enumerate(loader):   # quality labels, if any, are for the MoE
        if step == steps:
            break
        images, targets = images.to(device), targets.to(device)
        with autocast(device):
            logits = model(images)
            if remap is not None:
                logits, targets = logits[:, covered], remap[targets]
            loss = loss_fn(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(targets)
        count += len(targets)
    return total / max(count, 1)


def validate(model, dataset, device, batch_size, workers):
    """Top-1 on synthetic val (0 if empty): picks the best epoch, never a test set."""
    if not len(dataset):
        return 0.0
    return score(dataset.items, predict_top5(model, dataset, device, batch_size, workers))["top1"]


def make_optimizer(model, cfg):
    """The head learns at lr; the pretrained rest at lr * backbone_lr_scale, so it changes gently."""
    head = getattr(model, "head_name", None)
    head_params = [p for n, p in model.named_parameters() if head and n.startswith(head + ".")]
    other_params = [p for n, p in model.named_parameters() if not (head and n.startswith(head + "."))]
    groups = [{"params": other_params, "lr": cfg["lr"] * cfg.get("backbone_lr_scale", 1.0)},
              {"params": head_params, "lr": cfg["lr"]}]
    groups = [g for g in groups if g["params"]]  # no head_name: one group for everything
    if cfg["name"] == "sgd":
        return torch.optim.SGD(groups, momentum=cfg["momentum"], nesterov=True, weight_decay=cfg["weight_decay"])
    if cfg["name"] == "adamw":
        return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    raise ValueError(f"unknown optimizer '{cfg['name']}': use sgd or adamw")


def make_scheduler(optimizer, total_steps, warmup_steps):
    """Learning rate: linear warmup, then a cosine curve down to zero. Stepped every batch."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best}, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    """(epochs done, best val top-1): (0, -1) when starting fresh."""
    if not path.exists():
        return 0, -1.0
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best"]


def log_epoch(run_dir, log, epoch, epochs, loss, val_top1, lr, seconds):
    entry = {"epoch": epoch, "train_loss": round(loss, 4), "val_top1": round(val_top1, 4), "lr": lr,
             "seconds": round(seconds, 1)}
    with open(run_dir / "train_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    log(f"epoch {epoch}/{epochs}: loss {loss:.3f}, val top-1 {val_top1:.1%} ({seconds:.0f} s)")


# --- evaluation -------------------------------------------------------------------------------

def degraded_name(cfg):
    """Name of the degraded test copy: the data plus the damage pieces, e.g.
    es_val_train_degraded_phone_v2_vizwiz_v1, so copies made with different damage never share a name."""
    pieces = [cfg["train"][k]["name"] for k in ("camera_sim", "corruptions") if cfg["train"].get(k)]
    return "_".join([cfg["data"]["name"], "degraded", *pieces])


def scored_sets(cfg):
    """(data cfg, transform) for every dataset a run scores: the eval sets, the training data's own
    test split, and with a degrading recipe a degraded copy of that split."""
    clean = build_transform(cfg["model"], train=False)
    datasets = [(d, clean) for d in cfg["eval"]]
    trained = cfg["train"]["epochs"] > 0
    if trained and cfg["data"]["name"] not in [d["name"] for d in cfg["eval"]]:
        datasets.append((cfg["data"], clean))
    if trained and degrades(cfg["train"]):
        datasets.append(({**cfg["data"], "name": degraded_name(cfg)}, build_degraded_eval(cfg["model"], cfg["train"])))
    return datasets


def scored_names(cfg):
    return [d["name"] for d, _ in scored_sets(cfg)]


def evaluate_all(model, cfg, seed, run_dir, device, log):
    """Score every dataset in scored_sets. True if none was missing. An empty one (es-val has no
    test slice) gets a metrics file with n = 0, which the report leaves out."""
    datasets = scored_sets(cfg)
    trained = cfg["train"]["epochs"] > 0
    context = {"experiment": cfg["experiment"], "seed": seed, "model": cfg["model"]["name"],
               "train_data": cfg["data"]["name"] if trained else None,
               "git_commit": git_commit(), "created": datetime.now().isoformat(timespec="seconds")}

    complete = True
    for data_cfg, transform in datasets:
        try:
            dataset = get_dataset(data_cfg, "test", transform)
        except FileNotFoundError as e:
            log(f"Skipping {data_cfg['name']}: {e}")
            complete = False
            continue
        path = run_dir / "metrics" / f"{data_cfg['name']}.json"
        path.parent.mkdir(exist_ok=True)
        if not len(dataset):   # e.g. ImageNet-ES es-val has no test slice: es-test is its test
            log(f"{data_cfg['name']}: no test images, nothing to score")
            path.write_text(json.dumps({**context, "dataset": data_cfg["name"], "n": 0, "top1": None, "top5": None}))
            continue
        metrics = evaluate(model, dataset, data_cfg, device, cfg["model"]["batch_size"], cfg["train"]["num_workers"])
        path.write_text(json.dumps({**context, "dataset": data_cfg["name"], **metrics}, indent=1))
        log(f"{data_cfg['name']}: top-1 {percent(metrics['top1'])}, top-5 {percent(metrics['top5'])} "
            f"({metrics['n']} images)")
    return complete


# --- helpers ----------------------------------------------------------------------------------

def percent(x):
    return "-" if x is None else f"{x:.1%}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit():
    """The commit the code ran from, with "+changes" if the working tree differs from it."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")
