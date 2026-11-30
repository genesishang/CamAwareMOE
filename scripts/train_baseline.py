"""Fine-tune a plain MobileNetV3 (no experts, no settings) on Tiny-ImageNet (+ real ES photos).

Runs on a Mac (Apple GPU, "mps"), an NVIDIA GPU or the CPU.

    # quick check that everything works (a few minutes)
    python scripts/train_baseline.py --mode clean --per-class 20 --epochs 1 --es-limit 300

    # the real runs: one per data version and seed
    python scripts/train_baseline.py --mode clean --seed 0
    python scripts/train_baseline.py --mode mixed --seed 1
    # old setup (Tiny only, my own 450/50 split)
    python scripts/train_baseline.py --mode clean --train-data tiny --split old
    # plus 20,000 pre-generated images, half from each CSV
    python scripts/train_baseline.py --mode clean --extra a.csv,b.csv --extra-n 20000

Data (default --split index: the team's fixed splits in data/index/):
    training    Tiny role=train (damaged by --mode), plus with --train-data tiny+es
                real ES photos (es-val, role=train, manual settings; never damaged).
                --es-share sets the share of every batch that comes from ES.
                One epoch = as many images as Tiny's training set.
    extra       --extra CSVs (team index format: path, label, optional role /
                wnid): pre-generated images that join the Tiny side of every
                batch. They get the normal training transform but no damage
                from --mode (--extra-mode geometric adds framing / rotation /
                obscured). The number of steps stays that of Tiny alone.
    held-out    Tiny role=tune, clean and with fixed damage (as before)
    validation  ES role=tune: a fixed ~3,000-photo sample after every epoch
                (auto-exposure and manual accuracy). best.pt = best ES-tune auto.
                At the end, the full ES-tune set is checked with best.pt.
The test sets (ES-test, VizWiz) are only used by scripts/eval_es.py.

Each run writes results/<run-name>/ (run name = <model>_<train-data>_<mode>_s<seed>):
    model.pt       weights after the last epoch
    best.pt        weights from the epoch with the best ES-tune auto accuracy
    history.json   loss, held-out and ES-tune accuracy after every epoch
    summary.json   best epoch and the full ES-tune check
    config.json    the settings used, so the run can be repeated
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data import (ESIndexed, MixedBatchSampler, TinyAugmented, TinyPlusES, collate,  # noqa: E402
                  es_rows, es_tune_sample, load_extra, make_transform, tiny_from_index, tiny_split)
from evaluate import predict, summarize  # noqa: E402
from models import build_model, count_parameters  # noqa: E402


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Same seed -> same data order, damage and starting head weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def es_accuracy(model, loader, device):
    """ES accuracy overall and by capture type (auto / manual)."""
    df = predict(model, loader, device)
    out = {"all": float(summarize(df)["overall"])}
    for cap, part in df.groupby("capture"):
        out[cap] = float(summarize(part)["overall"])
    return out, df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="clean", choices=["clean", "flaws", "camera", "mixed", "geometric"],
                   help="which damage to add to the Tiny training images")
    p.add_argument("--train-data", default="tiny+es", choices=["tiny", "tiny+es"])
    p.add_argument("--es-share", type=float, default=0.5, help="share of each batch from real ES photos")
    p.add_argument("--split", default="index", choices=["index", "old"],
                   help="index: team splits in data/index/; old: my own 450/50 Tiny split")
    p.add_argument("--index-dir", default=str(ROOT / "data" / "index"))
    p.add_argument("--model", default="mobilenet_v3")
    p.add_argument("--tiny-root", default=str(ROOT / "data" / "tiny-imagenet-200"))
    p.add_argument("--per-class", type=int, default=450, help="Tiny training images per class (max 450)")
    p.add_argument("--es-limit", type=int, default=None,
                   help="small tests: use only this many ES train photos and ES-tune photos")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate for the new last layer")
    p.add_argument("--backbone-lr", type=float, default=2e-4, help="learning rate for the pretrained layers")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--p-clean", type=float, default=0.2, help="share of training images left clean")
    p.add_argument("--flaw-weights", default="uniform", choices=["uniform", "vizwiz"],
                   help="keep uniform: the vizwiz weights were counted on the VizWiz test photos")
    p.add_argument("--extra", default=None,
                   help="comma-separated CSVs of extra pre-generated training images (path, label[, role, wnid])")
    p.add_argument("--extra-n", type=int, default=0,
                   help="total extra images, split evenly over the CSVs, class-balanced (0 = all)")
    p.add_argument("--extra-root", action="append", default=[], metavar="OLD=NEW",
                   help="rewrite extra paths starting with OLD to start with NEW (repeatable)")
    p.add_argument("--extra-mode", default="none", choices=["none", "geometric"],
                   help="damage added to the extra images on the fly: none, or framing / rotation / obscured")
    p.add_argument("--no-full-tune", action="store_true", help="skip the full ES-tune check at the end")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    if args.split == "old" and args.train_data != "tiny":
        p.error("--split old only supports --train-data tiny (the ES splits come from the index)")
    roots = []
    for r in args.extra_root:
        if "=" not in r:
            p.error(f"--extra-root needs OLD=NEW, got {r!r}")
        roots.append(tuple(r.split("=", 1)))
    extra_csvs = [c for c in (args.extra or "").split(",") if c]
    set_seed(args.seed)
    device = pick_device(args.device)
    run = args.run_name or f"{args.model}_{args.train_data}_{args.mode}_s{args.seed}"
    if extra_csvs and not args.run_name:  # never write over the runs without extras
        run += f"_extra{args.extra_n or 'all'}" + ("_geo" if args.extra_mode == "geometric" else "")
    out = ROOT / "results" / run
    print(f"Run {run} on {device}", flush=True)

    # ---- Tiny-ImageNet ----
    if args.split == "index":
        train_items, hold_items = tiny_from_index(args.index_dir)
    else:
        train_items, hold_items = tiny_split(args.tiny_root, seed=args.seed)
    if args.per_class < 450:  # smaller run: keep the first N per class
        by_class = {}
        for path, lab in train_items:
            by_class.setdefault(lab, []).append((path, lab))
        train_items = [x for lab in sorted(by_class) for x in by_class[lab][: args.per_class]]
        hold_items = hold_items[:: max(1, 450 // args.per_class)]

    train_tf, test_tf = make_transform(args.img_size, train=True), make_transform(args.img_size)
    tiny_train = TinyAugmented(train_items, args.mode, train_tf,
                               p_clean=args.p_clean, flaw_weights=args.flaw_weights)
    hold_clean = TinyAugmented(hold_items, "clean", test_tf)
    hold_damaged = TinyAugmented(hold_items, "mixed", test_tf, p_clean=0.0, fixed=True, seed=123)

    # ---- extra pre-generated images (join the Tiny side of each batch) ----
    extra_sets = load_extra(extra_csvs, args.extra_n, args.seed, roots, args.index_dir) if extra_csvs else []
    extra_items = [x for _, items in extra_sets for x in items]
    pool = tiny_train
    if extra_items:
        extra_ds = TinyAugmented(extra_items, "geometric" if args.extra_mode == "geometric" else "clean",
                                 train_tf, p_clean=args.p_clean, source="extra")
        pool = ConcatDataset([tiny_train, extra_ds])
    config = dict(vars(args), extra_used={c: len(items) for c, items in extra_sets})
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    # ---- ImageNet-ES ----
    es_train = None
    if args.train_data == "tiny+es":
        rows = es_rows("train", "manual", args.index_dir)
        if args.es_limit:
            rows = rows.sample(n=min(args.es_limit, len(rows)), random_state=0)
        es_train = ESIndexed(rows, train_tf)
    tune_full = tune_sample = None
    if args.split == "index":
        tune_sample = es_tune_sample(index_dir=args.index_dir)
        tune_full = es_rows("tune", index_dir=args.index_dir)
        if args.es_limit:
            tune_sample = tune_sample.sample(n=min(args.es_limit, len(tune_sample)), random_state=0)
            tune_full = tune_full.sample(n=min(args.es_limit, len(tune_full)), random_state=0)

    kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)
    # One epoch = one pass of Tiny alone (not Tiny + extras), so runs with and
    # without extras train for the same number of steps.
    n_batches = len(tiny_train) // args.batch_size
    if es_train is not None:
        train_ds = TinyPlusES(pool, es_train)
        sampler = MixedBatchSampler(len(pool), len(es_train), args.batch_size,
                                    args.es_share, n_batches, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=sampler, **kw)
    elif extra_items:
        sampler = MixedBatchSampler(len(pool), 0, args.batch_size, 0.0, n_batches, seed=args.seed)
        train_loader = DataLoader(pool, batch_sampler=sampler, **kw)
    else:
        train_loader = DataLoader(tiny_train, batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, **kw)
    check = dict(batch_size=args.batch_size, **kw)
    hold_loaders = {"holdout_clean": DataLoader(hold_clean, **check),
                    "holdout_damaged": DataLoader(hold_damaged, **check)}
    tune_loader = DataLoader(ESIndexed(tune_sample, test_tf), **check) if tune_sample is not None else None
    print(f"{len(tiny_train)} Tiny training images"
          + (f" + {len(es_train)} ES training photos ({args.es_share:.0%} of each batch)" if es_train else "")
          + f", {len(hold_items)} Tiny held out"
          + (f", {len(tune_sample)} ES-tune photos per epoch" if tune_sample is not None else ""), flush=True)
    k_es = int(round(args.batch_size * args.es_share)) if es_train is not None else 0
    parts = [f"tiny {len(tiny_train)}"] + [f"extra {Path(c).name} {len(it)}" for c, it in extra_sets]
    if es_train is not None:
        parts.append(f"es {len(es_train)}")
    print(f"Images per source: {', '.join(parts)}. Each batch: {args.batch_size - k_es} from tiny"
          + (" + extra" if extra_items else "") + (f", {k_es} from es" if k_es else "")
          + f". Steps per epoch: {len(train_loader)}", flush=True)

    # ---- model ----
    model = build_model(args.model).to(device)
    print(f"{args.model}: {count_parameters(model) / 1e6:.1f}M parameters", flush=True)
    head = model.classifier[-1] if hasattr(model, "classifier") else model.fc
    head_ids = {id(q) for q in head.parameters()}
    backbone = [q for q in model.parameters() if id(q) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                             {"params": head.parameters(), "lr": args.lr}], weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.backbone_lr, args.lr],
                                                total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def save(path):
        torch.save({"model": args.model, "state_dict": model.state_dict(), "config": vars(args)}, path)

    # ---- training ----
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, correct, loss_sum = time.time(), 0, 0, 0.0
        for i, (images, labels, _) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            loss = loss_fn(scores, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
            if i % 50 == 0 or i == len(train_loader):
                el = time.time() - t0
                print(f"  epoch {epoch} step {i}/{len(train_loader)}  loss {loss_sum / total:.3f}  "
                      f"train acc {100 * correct / total:.1f}%  ({el:.0f}s, {el / i:.2f} s/step)", flush=True)

        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_acc": 100 * correct / total,
               "seconds": round(time.time() - t0)}
        for name, loader in hold_loaders.items():
            row[name] = summarize(predict(model, loader, device))["overall"]
        msg = f"epoch {epoch}: held-out clean {row['holdout_clean']:.1f}%, damaged {row['holdout_damaged']:.1f}%"
        if tune_loader is not None:
            acc, _ = es_accuracy(model, tune_loader, device)
            row["es_tune_auto"], row["es_tune_manual"] = acc.get("auto"), acc.get("manual")
            msg += f", ES-tune auto {acc.get('auto', float('nan')):.1f}%, manual {acc.get('manual', float('nan')):.1f}%"
        history.append(row)
        print(msg, flush=True)
        save(out / "model.pt")
        score = row.get("es_tune_auto")
        if score is None:  # no ES validation (old split): keep the last epoch
            score = epoch
        if best is None or score > best[1]:
            best = (epoch, score)
            save(out / "best.pt")
            print(f"  new best.pt (epoch {epoch})", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    summary = {"best_epoch": best[0], "best_row": history[best[0] - 1]}
    if tune_full is not None and not args.no_full_tune:
        print(f"Full ES-tune check with best.pt ({len(tune_full)} photos) ...", flush=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"])
        acc, df = es_accuracy(model, DataLoader(ESIndexed(tune_full, test_tf), **check), device)
        summary["es_tune_full"] = acc
        summary["es_tune_full_n"] = len(tune_full)
        print(f"  full ES-tune: auto {acc.get('auto', float('nan')):.1f}%, "
              f"manual {acc.get('manual', float('nan')):.1f}%", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Saved {out / 'best.pt'} (epoch {best[0]}) and {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
