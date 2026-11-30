"""Train a plain classifier (ResNet-50 or MobileNet) on real data plus optional synthetic data,
then test it on ImageNet-ES test (auto-exposure and manual photos separately), clean Tiny
photos and, optionally, VizWiz-Classification.

    python -m classify.train_classifier --arch resnet50 --out runs/cls/resnet50_real
    python -m classify.train_classifier --arch resnet50 --out runs/cls/resnet50_gan \
        --extra data/synth_es_manual/index_train.csv,data/synth_es_auto/index_train.csv,data/synth_vizwiz/index_train.csv \
        --extra-n 90000

Training data : Tiny-ImageNet train + ImageNet-ES training scenes (--real) + synthetic (--extra).
Checkpoint    : the epoch with the best accuracy on ImageNet-ES tune scenes.
Test          : ImageNet-ES test split (never used before the end), reported overall, for
                auto-exposure photos, and for manual photos; Tiny tune photos (clean);
                VizWiz-Classification if --vizwiz-test is given.
Writes results.json, best.pt and one predictions_<set>.csv per test set (one row per photo).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import config as C
from gan.amp import Precision, step

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Images(Dataset):
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df.path.tolist(), df.label.astype(int).tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i], i


def build_model(arch, n_classes, pretrained):
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "mobilenet_v2":
        m = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m


def load_training_data(args, rng):
    es, tiny = pd.read_csv(C.ES_INDEX), pd.read_csv(C.TINY_INDEX)
    parts = []
    if "tiny" in args.real:
        parts.append(tiny[tiny.role == "train"].assign(source="tiny"))
    if "es" in args.real:
        parts.append(es[(es.split == "es-val") & (es.role == "train")].assign(source="es_real"))
    extra = []
    for csv in [c for c in args.extra.split(",") if c]:
        d = pd.read_csv(csv)
        extra.append(d[d.role == "train"] if "role" in d else d)
    if extra:
        # Same total for every method: split --extra-n evenly across the synthetic sets given.
        per = args.extra_n // len(extra) if args.extra_n else None
        for d in extra:
            if per is not None:
                if len(d) < per:
                    raise SystemExit(f"only {len(d)} synthetic images in a set, need {per}")
                d = d.sample(per, random_state=args.seed)
            parts.append(d.assign(source=d.get("source", "synthetic")))
    df = pd.concat(parts, ignore_index=True)[["path", "label", "source"]]
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=args.seed)
    return df


@torch.no_grad()
def predict(model, df, tf, args, dev, prec):
    dl = DataLoader(Images(df, tf), batch_size=args.batch * 2, num_workers=args.workers)
    model.eval()
    allowed = None
    if args.restrict_to is not None and "vizwiz" in df.attrs.get("name", ""):
        allowed = torch.zeros(args.n_classes, dtype=torch.bool, device=dev)
        allowed[args.restrict_to] = True
    preds = np.zeros(len(df), dtype=int)
    for x, _, idx in dl:
        with prec.autocast():
            logits = model(x.to(dev, non_blocking=True)).float()
        if allowed is not None:   # VizWiz: only choose among classes that VizWiz can score
            logits[:, ~allowed] = -1e9
        preds[idx.numpy()] = logits.argmax(1).cpu().numpy()
    return preds


def evaluate(model, sets, tf, args, dev, prec, out=None):
    res = {}
    for name, df in sets.items():
        df.attrs["name"] = name
        p = predict(model, df, tf, args, dev, prec)
        if "labels" in df:   # VizWiz: several valid answers per photo; correct if the guess is any of them
            ok = np.array([int(q) in set(map(int, str(ls).split(";"))) for q, ls in zip(p, df["labels"])])
        else:
            ok = p == df.label.to_numpy()
        res[name] = float(ok.mean())
        d = df.copy()
        d["pred"], d["correct"] = p, ok
        if out is not None:
            d.to_csv(out / f"predictions_{name}.csv", index=False)
        for col in ["capture", "light"]:              # ImageNet-ES breakdowns
            if col in d and d[col].notna().any():
                for k, g in d.groupby(col):
                    res[f"{name}/{col}={k}"] = float(g.correct.mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "mobilenet_v3_large", "mobilenet_v2"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--real", default="tiny,es", help="real training data: tiny, es, or both")
    ap.add_argument("--extra", default="", help="comma-separated synthetic index CSVs")
    ap.add_argument("--extra-n", type=int, default=0, help="total synthetic images used (0 = all)")
    ap.add_argument("--vizwiz-test", default="", help="CSV with path,label for VizWiz-Classification")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="subsample every set (testing only)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    prec = Precision(dev)
    args.n_classes = len(Path(C.CLASSES_FILE).read_text().split())

    train_df = load_training_data(args, random.Random(args.seed))
    es, tiny = pd.read_csv(C.ES_INDEX), pd.read_csv(C.TINY_INDEX)
    lim = (lambda d: d.sample(min(args.limit, len(d)), random_state=0)) if args.limit else (lambda d: d)
    tune = {"es_tune": lim(es[(es.split == "es-val") & (es.role == "tune")])}
    test = {"es_test": lim(es[es.split == "es-test"]),
            "tiny_clean": lim(tiny[tiny.role == "tune"])}
    args.restrict_to = None
    if args.vizwiz_test:
        # CSV columns: path, labels ("12;45" = Tiny class ids, all within the shared classes),
        # plus any flaw columns (copied into predictions_vizwiz.csv for per-flaw breakdowns).
        vz = pd.read_csv(args.vizwiz_test)
        if "label" not in vz:
            vz["label"] = vz["labels"].astype(str).str.split(";").str[0].astype(int)
        test["vizwiz"] = lim(vz)
        allowed = vz["labels"] if "labels" in vz else vz["label"]
        args.restrict_to = sorted({int(c) for ls in allowed for c in str(ls).split(";")})
        print(f"VizWiz: {len(vz)} photos, guesses restricted to {len(args.restrict_to)} classes")
    print(f"device: {prec.describe()}")
    print("training images by source:\n" + train_df.source.value_counts().to_string())
    print("test sets: " + ", ".join(f"{k}={len(v)}" for k, v in test.items()))

    norm = T.Normalize(MEAN, STD)
    train_tf = T.Compose([T.RandomResizedCrop(args.res, scale=(0.5, 1.0), antialias=True),
                          T.RandomHorizontalFlip(), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize(args.res, antialias=True), T.CenterCrop(args.res), T.ToTensor(), norm])

    model = build_model(args.arch, args.n_classes, not args.no_pretrained).to(dev)
    model = model.to(memory_format=torch.channels_last)
    dl = DataLoader(Images(train_df, train_tf), batch_size=args.batch, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=dev.type == "cuda",
                    persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    scaler = prec.scaler()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for i, (x, y, _) in enumerate(dl):
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            with prec.autocast():
                loss = loss_fn(model(x), y.to(dev))
            step(scaler, loss, opt); sched.step()
            run += loss.item()
            if i % 200 == 0:
                print(f"epoch {ep} step {i}/{len(dl)} loss {loss.item():.3f}", flush=True)
        tr = evaluate(model, tune, eval_tf, args, dev, prec)
        tune_acc, tune_ae = tr["es_tune"], tr.get("es_tune/capture=auto", float("nan"))
        history.append(dict(epoch=ep, loss=run / len(dl), es_tune=tune_acc, es_tune_ae=tune_ae,
                            minutes=(time.time() - t0) / 60))
        print(f"== epoch {ep}: train loss {run / len(dl):.3f}  ES tune acc {tune_acc:.4f}  "
              f"(AE {tune_ae:.4f})  ({history[-1]['minutes']:.1f} min)", flush=True)
        if tune_acc > best:
            best = tune_acc
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, out / "best.pt")

    ck = torch.load(out / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    results = evaluate(model, test, eval_tf, args, dev, prec, out=out)
    summary = {"arch": args.arch, "extra": args.extra, "extra_n": args.extra_n, "best_epoch": ck["epoch"],
               "es_tune": best, "es_tune_ae": history[ck["epoch"] - 1]["es_tune_ae"], "test": results, "history": history,
               "n_train": train_df.source.value_counts().to_dict()}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    print("\n== test results (best epoch %d) ==" % ck["epoch"])
    for k, v in results.items():
        print(f"  {k:32s} {100 * v:6.2f}%")


if __name__ == "__main__":
    main()
