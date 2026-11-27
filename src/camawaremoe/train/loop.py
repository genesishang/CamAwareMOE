"""One seed of an experiment: fine-tune the model (unless train: none), then score it.

Everything goes to the run folder, <data root>/runs/<experiment>/seed<k>/:

    config.yaml        the experiment as run (all pieces merged)
    train_log.jsonl    one line per epoch: loss, val top-1, learning rate, time
    last.pt            model + optimizer state after the latest epoch (to resume)
    best.pt            model weights from the epoch with the best synthetic-val top-1
    metrics/<dataset>.json
    done               written once every eval dataset is scored; a finished run is skipped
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

from ..data.datasets import get_dataset
from ..data.transforms import build_transform
from ..eval.evaluate import evaluate, predict_top5, score
from ..models import build_model
from ..utils.device import autocast
from ..utils.paths import REPO_ROOT


def run(cfg, seed, run_dir, device, limit_batches=None, log=print):
    if (run_dir / "done").exists():
        log(f"Already done: {run_dir} (use --force to redo it)")
        return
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
    """Train for cfg["train"]["epochs"], resuming from last.pt; leaves the model at its best epoch."""
    model_cfg, train_cfg = cfg["model"], cfg["train"]
    epochs, batch_size, workers = train_cfg["epochs"], model_cfg["batch_size"], train_cfg["num_workers"]

    train_set = get_dataset(cfg["data"], "train", build_transform(model_cfg, train=True))
    val_set = get_dataset(cfg["data"], "val", build_transform(model_cfg, train=False))
    log(f"Training on {cfg['data']['name']}: {len(train_set)} train, {len(val_set)} val images")
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True)
    steps = min(len(loader), limit_batches or len(loader))

    optimizer = make_optimizer(model, model_cfg["optimizer"])
    scheduler = make_scheduler(optimizer, epochs * steps, round(train_cfg["warmup_epochs"] * steps))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=train_cfg["label_smoothing"])
    done_epochs, best = load_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, device)
    if done_epochs:
        log(f"Resuming after epoch {done_epochs}")

    for epoch in range(done_epochs + 1, epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, loader, steps, loss_fn, optimizer, scheduler, device)
        val_top1 = validate(model, val_set, device, batch_size, workers)
        log_epoch(run_dir, log, epoch, epochs, loss, val_top1, scheduler.get_last_lr()[-1], time.time() - start)
        if val_top1 >= best:
            best = val_top1
            torch.save(model.state_dict(), run_dir / "best.pt")
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, best)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))


def train_one_epoch(model, loader, steps, loss_fn, optimizer, scheduler, device):
    """Returns the mean training loss."""
    model.train()
    total, count = 0.0, 0
    for step, (images, targets, _) in enumerate(loader):
        if step == steps:
            break
        images, targets = images.to(device), targets.to(device)
        with autocast(device):
            loss = loss_fn(model(images), targets)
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

def evaluate_all(model, cfg, seed, run_dir, device, log):
    """Score on each eval dataset (plus the training data's own test split). True if none was missing."""
    datasets = list(cfg["eval"])
    if cfg["train"]["epochs"] > 0 and cfg["data"]["name"] not in [d["name"] for d in datasets]:
        datasets.append(cfg["data"])
    context = {"experiment": cfg["experiment"], "seed": seed, "model": cfg["model"]["name"],
               "train_data": cfg["data"]["name"] if cfg["train"]["epochs"] > 0 else None,
               "git_commit": git_commit(), "created": datetime.now().isoformat(timespec="seconds")}
    transform = build_transform(cfg["model"], train=False)

    complete = True
    for data_cfg in datasets:
        try:
            dataset = get_dataset(data_cfg, "test", transform)
        except FileNotFoundError as e:
            log(f"Skipping {data_cfg['name']}: {e}")
            complete = False
            continue
        metrics = evaluate(model, dataset, data_cfg, device, cfg["model"]["batch_size"], cfg["train"]["num_workers"])
        path = run_dir / "metrics" / f"{data_cfg['name']}.json"
        path.parent.mkdir(exist_ok=True)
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
