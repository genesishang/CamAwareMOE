"""Fine-tune a plain MobileNetV3 (no experts, no settings) on Tiny-ImageNet.

Runs on a Mac (Apple GPU, "mps"), an NVIDIA GPU or the CPU.

    # quick check that everything works (a few minutes)
    python scripts/train_baseline.py --mode clean --per-class 40 --epochs 1

    # the real runs: one per data version
    python scripts/train_baseline.py --mode clean
    python scripts/train_baseline.py --mode flaws
    python scripts/train_baseline.py --mode camera
    python scripts/train_baseline.py --mode mixed

Each run writes results/<run-name>/:
    model.pt       final weights
    history.json   loss and held-out accuracy after every epoch
    config.json    the settings used, so the run can be repeated
Then test it with scripts/eval_es.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data import TinyAugmented, collate, make_transform, tiny_split  # noqa: E402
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="clean", choices=["clean", "flaws", "camera", "mixed"],
                   help="which damage to add to the training images")
    p.add_argument("--model", default="mobilenet_v3")
    p.add_argument("--tiny-root", default=str(ROOT / "data" / "tiny-imagenet-200"))
    p.add_argument("--per-class", type=int, default=450, help="training images per class (max 450)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate for the new last layer")
    p.add_argument("--backbone-lr", type=float, default=2e-4, help="learning rate for the pretrained layers")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--p-clean", type=float, default=0.2, help="share of training images left clean")
    p.add_argument("--flaw-weights", default="uniform", choices=["uniform", "vizwiz"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run = args.run_name or f"{args.model}_{args.mode}"
    out = ROOT / "results" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"Run {run} on {device}")

    # ---- data ----
    train_items, hold_items = tiny_split(args.tiny_root, seed=args.seed)
    if args.per_class < 450:  # smaller run: keep the first N per class
        by_class = {}
        for path, lab in train_items:
            by_class.setdefault(lab, []).append((path, lab))
        train_items = [x for lab in sorted(by_class) for x in by_class[lab][: args.per_class]]
        hold_items = hold_items[:: max(1, 450 // args.per_class)]

    train_ds = TinyAugmented(train_items, args.mode, make_transform(args.img_size, train=True),
                             p_clean=args.p_clean, flaw_weights=args.flaw_weights)
    # Two fixed held-out checks: clean images, and the same images with damage.
    hold_clean = TinyAugmented(hold_items, "clean", make_transform(args.img_size))
    hold_damaged = TinyAugmented(hold_items, "mixed", make_transform(args.img_size),
                                 p_clean=0.0, fixed=True, seed=123)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
              persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    hold_loaders = {"holdout_clean": DataLoader(hold_clean, **kw),
                    "holdout_damaged": DataLoader(hold_damaged, **kw)}
    print(f"{len(train_ds)} training images, {len(hold_clean)} held out")

    # ---- model ----
    model = build_model(args.model).to(device)
    print(f"{args.model}: {count_parameters(model) / 1e6:.1f}M parameters")
    head = model.classifier[-1] if hasattr(model, "classifier") else model.fc
    head_ids = {id(q) for q in head.parameters()}
    backbone = [q for q in model.parameters() if id(q) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                             {"params": head.parameters(), "lr": args.lr}], weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.backbone_lr, args.lr],
                                                total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ---- training ----
    history = []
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
                print(f"  epoch {epoch} step {i}/{len(train_loader)}  loss {loss_sum / total:.3f}  "
                      f"train acc {100 * correct / total:.1f}%  ({time.time() - t0:.0f}s)", flush=True)

        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_acc": 100 * correct / total,
               "seconds": round(time.time() - t0)}
        for name, loader in hold_loaders.items():
            row[name] = summarize(predict(model, loader, device))["overall"]
        history.append(row)
        print(f"epoch {epoch}: held-out clean {row['holdout_clean']:.1f}%, "
              f"damaged {row['holdout_damaged']:.1f}%")
        torch.save({"model": args.model, "state_dict": model.state_dict(), "config": vars(args)},
                   out / "model.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Done. Saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
