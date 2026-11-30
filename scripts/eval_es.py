"""Test a trained model (or the untouched pretrained MobileNet) on the test sets.

    # pretrained MobileNetV3, no training at all (the "pretrained only" row)
    python scripts/eval_es.py --pretrained-only

    # a model from train_baseline.py (best.pt = best epoch on ES-tune)
    python scripts/eval_es.py --checkpoint results/mobilenet_v3_tiny+es_clean_s0/best.pt

Tests (default --source index, rows from the team index in data/index/):
    es_test_auto    ES-test, auto exposure: the headline test (10,000 photos)
    vizwiz          VizWiz-Classification photos with at least one of the 55
                    classes shared with Tiny-ImageNet (2,397). The model may
                    only pick among those 55 classes; a guess is right if it
                    matches any of the photo's labels. Also per quality flag.
    es_test_manual  ES-test, manual settings (54,000 photos; optional)
    es_tune         ES-tune scenes, manual + auto (validation; optional)
Pick with --tests es_test_auto,vizwiz (the default). --limit N tests only N
random photos per test (for quick checks).

Writes, next to the checkpoint (or in results/pretrained_only/):
    test_summary.json      accuracy per test, per light / setting / quality flag
    test_predictions.csv   one row per photo: path, label, prediction, correct, then details

Old behaviour: --source folders tests every ES folder under --es-root (the
100-photo sample) and writes es_summary.json / es_predictions.csv.

    # shrink photos to 64x64 first, like the Tiny-ImageNet training images
    python scripts/eval_es.py --checkpoint .../best.pt --downsample 64
    -> files get a _down64 suffix (originals are kept)

    # a separate test without touching the existing files
    python scripts/eval_es.py --checkpoint .../best.pt --tests es_test_manual --tag manual
    -> test_summary_manual.json / test_predictions_manual.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import models as tv_models
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from class_names import TINY_IN_1K  # noqa: E402
from data import (ESIndexed, ImageNetES, VizWizCls, collate, es_rows, make_transform,  # noqa: E402
                  read_index, vizwiz_rows)
from evaluate import predict, summarize  # noqa: E402
from models import build_model  # noqa: E402

FOLDERS = [("es-test", "auto_exposure"), ("es-test", "param_control"), ("es-val", "param_control")]
TESTS = {"es_test_auto": ("test", "auto"), "es_test_manual": ("test", "manual"), "es_tune": ("tune", None)}


class PretrainedTo200(torch.nn.Module):
    """ImageNet-1K MobileNet, keeping only the scores of the 200 Tiny classes."""

    def __init__(self):
        super().__init__()
        self.net = tv_models.mobilenet_v3_large(weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT)
        self.register_buffer("keep", torch.tensor(TINY_IN_1K))

    def forward(self, x):
        return self.net(x)[:, self.keep]


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def groups(df, col):
    return summarize(df, col)["per_group"] if col in df and df[col].nunique() > 0 else {}


def vizwiz_flags(df):
    """Accuracy for photos carrying each quality flag (a photo can carry several)."""
    out = {}
    for flag in ["BLR", "DRK", "BRT", "FRM", "OBS", "ROT", "OTH", "none", "unknown"]:
        has = df["flags"].str.split("|").apply(lambda fs: flag in fs)
        if has.any():
            out[flag] = {"accuracy": 100.0 * df.loc[has, "correct"].mean(), "n_images": int(has.sum())}
    return out


def check_vizwiz_not_in_training(index_dir):
    """VizWiz photos must never be in training: the training data is only
    Tiny-ImageNet and ImageNet-ES (both listed in the index)."""
    for name in ["tiny_imagenet", "imagenet_es"]:
        df = read_index(name, index_dir)
        n = df.path.str.contains("VizWiz_", regex=False).sum()
        if n:
            raise SystemExit(f"{n} VizWiz photos found in {name}.csv: the VizWiz test would not be clean")


def per_photo(frames):
    """All predictions, with path, label, prediction and correct as the first columns."""
    df = pd.concat(frames).rename(columns={"pred": "prediction"})
    first = ["path", "label", "prediction", "correct"]
    return df[first + [c for c in df.columns if c not in first]]


def run_index(args, model, device, tf, out, suffix):
    frames, summary = [], {}
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    for test in args.tests.split(","):
        if test == "vizwiz":
            check_vizwiz_not_in_training(args.index_dir)
            rows, shared = vizwiz_rows(args.vizwiz_root)
            if args.limit:
                rows = pd.Series(rows).sample(n=min(args.limit, len(rows)), random_state=0).tolist()
            ds = VizWizCls(rows, tf, args.downsample)
            df = predict(model, DataLoader(ds, **kw), device, allowed_classes=shared)
            labels = df["labels"].str.split("|").apply(lambda ls: {int(x) for x in ls})
            df["correct"] = [p in ls for p, ls in zip(df["pred"], labels)]
            summary[test] = {"overall": float(summarize(df)["overall"]), "n_images": len(df),
                             "n_classes": len(shared), "by_flag": vizwiz_flags(df)}
        else:
            role, capture = TESTS[test]
            rows = es_rows(role, capture, args.index_dir)
            if args.limit:
                rows = rows.sample(n=min(args.limit, len(rows)), random_state=0)
            ds = ESIndexed(rows, tf, args.downsample)
            df = predict(model, DataLoader(ds, **kw), device)
            summary[test] = {"overall": float(summarize(df)["overall"]), "n_images": len(df),
                             "by_light": groups(df, "light"), "by_setting": groups(df, "param")}
            if test == "es_tune":
                summary[test]["by_capture"] = groups(df, "capture")
        df["test"] = test
        frames.append(df)
        print(f"{test:16s} {summary[test]['overall']:5.1f}%  ({len(df)} photos)", flush=True)
    per_photo(frames).to_csv(out / f"test_predictions{suffix}.csv", index=False)
    (out / f"test_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out / f'test_summary{suffix}.json'}")


def run_folders(args, model, device, tf, out, suffix):
    """Old behaviour: every ES folder under --es-root (e.g. the 100-photo sample)."""
    frames, summary = [], {}
    for split, kind in FOLDERS:
        if not Path(args.es_root, split, kind).exists():
            print(f"skip {split}/{kind}: not found under {args.es_root}")
            continue
        ds = ImageNetES(args.es_root, split, kind, tf, es_repo=args.es_repo)
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
        df = predict(model, loader, device)
        df["folder"] = f"{split}/{kind}"
        frames.append(df)
        name = f"{split}/{kind}"
        summary[name] = {"overall": summarize(df)["overall"], "n_images": len(df),
                         "by_light": summarize(df, "light")["per_group"],
                         "by_setting": summarize(df, "param")["per_group"]}
        print(f"{name:24s} {summary[name]['overall']:5.1f}%  ({len(df)} photos)")
    if not frames:
        sys.exit(f"No ImageNet-ES folders found under {args.es_root}")
    per_photo(frames).to_csv(out / f"es_predictions{suffix}.csv", index=False)
    (out / f"es_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out / f'es_summary{suffix}.json'}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="best.pt or model.pt from train_baseline.py")
    g.add_argument("--pretrained-only", action="store_true")
    p.add_argument("--source", default="index", choices=["index", "folders"])
    p.add_argument("--tests", default="es_test_auto,vizwiz",
                   help="comma-separated: es_test_auto, vizwiz, es_test_manual, es_tune")
    p.add_argument("--limit", type=int, default=None, help="quick checks: N random photos per test")
    p.add_argument("--index-dir", default=str(ROOT / "data" / "index"))
    p.add_argument("--vizwiz-root", default=str(ROOT / "data" / "vizwiz"))
    p.add_argument("--es-root", default=str(ROOT / "data" / "imagenet_es_sample" / "ImageNet-ES"),
                   help="--source folders only")
    p.add_argument("--es-repo", default=str(ROOT / "data" / "imagenet-es-repo"),
                   help="--source folders only: cloned ImageNet-ES repo (settings of manual photos)")
    p.add_argument("--out-dir", default=None, help="where to save (default: next to the checkpoint)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--downsample", type=int, default=None, metavar="N",
                   help="first shrink each photo to NxN (e.g. 64, like Tiny-ImageNet), "
                        "then resize to --img-size; results get a _downN suffix")
    p.add_argument("--tag", default=None,
                   help="add _<tag> to the output file names, so earlier results are kept")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    if args.pretrained_only:
        model, out = PretrainedTo200(), ROOT / "results" / "pretrained_only"
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = build_model(ckpt["model"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        out = Path(args.checkpoint).parent
    out = Path(args.out_dir) if args.out_dir else out
    out.mkdir(parents=True, exist_ok=True)

    tf = make_transform(args.img_size)
    suffix = ""
    if args.downsample:
        suffix = f"_down{args.downsample}"
        print(f"Downsampling every photo to {args.downsample}x{args.downsample} first")
        if args.source == "folders":
            tf = transforms.Compose([transforms.Resize((args.downsample, args.downsample),
                                                       antialias=True), tf])
    if args.tag:
        suffix += f"_{args.tag}"
    if args.source == "index":
        run_index(args, model, device, tf, out, suffix)
    else:
        run_folders(args, model, device, tf, out, suffix)


if __name__ == "__main__":
    main()
