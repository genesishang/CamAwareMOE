"""Test a trained model (or an untouched pretrained one) on the test sets.

    # pretrained, no training at all (experiment table row 1: 1a ResNet-50, 1b ResNet-152, 1c MobileNetV3)
    python -m baselines.test --pretrained-only                     # MobileNetV3 -> pretrained_only/
    python -m baselines.test --pretrained-only --model resnet50    # -> pretrained_only_resnet50/

    # a model from baselines.train (best.pt = best epoch on ES-tune)
    python -m baselines.test --checkpoint <data root>/runs/baselines/mobilenet_v3_tiny+es_clean_s0/best.pt

Tests (rows from the index, python -m baselines.index):
    es_test_auto    ES-test, auto exposure: the headline test (10,000 photos)
    vizwiz          VizWiz-Classification photos with at least one of the 55
                    classes shared with Tiny-ImageNet (2,397). The model may
                    only pick among those 55 classes; a guess is right if it
                    matches any of the photo's labels. Also per quality flag.
    vizwiz_200      The same 2,397 VizWiz photos, but the model may pick any of the
                    200 Tiny-ImageNet classes (no restriction to the 55); right
                    if it matches any of the photo's labels. A separate, harder
                    score next to vizwiz, which stays as it is; save it with
                    --tag vizwiz200 to keep test_summary.json untouched.
                    vizwiz200 is the same test (saved as vizwiz_200).
    es_test_manual  ES-test, manual settings (54,000 photos; optional)
    es_tune         ES-tune scenes, manual + auto (validation; optional)
    es_test_manual_settings  MoE / ResNet-50 + FiLM only: ES-test manual with the model reading the real
                    settings (f = 1, the teacher pass). An upper bound, never a result
                    (EXPERIMENT_CHOICES.md 13); the plan saves it with --tag manual_settings.
A model trained without the 55 VizWiz classes (baselines.train --classes no_vizwiz, row unseen) is scored on the
145 others only: ES photos of those classes, guesses limited to them (n_classes in the summary). It never saw a
VizWiz class, so the VizWiz tests refuse it; its routing on them is baselines.expert_check's (--classes 55).
Pick with --tests es_test_auto,vizwiz (the default). --limit N tests only N
random photos per test (for quick checks).

Writes, next to the checkpoint (or in <data root>/runs/baselines/pretrained_only[_<model>]/):
    test_summary.json      accuracy per test, per light / setting / quality flag
    test_predictions.csv   one row per photo: path, label, prediction, correct, then details

    # shrink photos to 64x64 first, like the Tiny-ImageNet training images
    python -m baselines.test --checkpoint .../best.pt --downsample 64
    -> files get a _down64 suffix (originals are kept)

    # VizWiz over all 200 Tiny classes, kept apart from the 55-class score
    python -m baselines.test --checkpoint .../best.pt --tests vizwiz_200 --tag vizwiz200
    -> test_summary_vizwiz200.json / test_predictions_vizwiz200.csv

    # a separate test without touching the existing files
    python -m baselines.test --checkpoint .../best.pt --tests es_test_manual --tag manual
    -> test_summary_manual.json / test_predictions_manual.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import models as tv_models

from camawaremoe.utils.device import pick_device

from .classes import TINY_IN_1K
from .common import runs_dir
from .data import ESIndexed, VizWizCls, class_subset, collate, es_rows, make_transform, read_index, vizwiz_rows
from .evaluate import predict, summarize
from .models import NUM_CLASSES, SETTINGS_MODELS, build_model

TESTS = {"es_test_auto": ("test", "auto"), "es_test_manual": ("test", "manual"), "es_tune": ("tune", None),
         "es_test_manual_settings": ("test", "manual")}
# The upper bound (EXPERIMENT_CHOICES.md 13): ES-test manual with the MoE's router reading the real settings (f = 1).
# A "with settings" reference for the teacher pass, never a result and never used to pick anything.
UPPER_BOUND = "es_test_manual_settings"
# VizWiz tests: name -> whether guesses are limited to the 55 classes VizWiz shares with Tiny-ImageNet.
VIZWIZ = {"vizwiz": True, "vizwiz_200": False}
ALIASES = {"vizwiz200": "vizwiz_200"}  # flaw-check's name for the same test
FLAGS = ["BLR", "DRK", "BRT", "FRM", "OBS", "ROT", "OTH", "none", "unknown"]


# --pretrained-only --model: torchvision's constructor and ImageNet-1K weights (the ones baselines.train starts from).
PRETRAINED = {
    "mobilenet_v3": (tv_models.mobilenet_v3_large, tv_models.MobileNet_V3_Large_Weights),
    "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights),
    "resnet152": (tv_models.resnet152, tv_models.ResNet152_Weights),
}


def pretrained_dir(model):
    """Where a pretrained-only model's results go: pretrained_only/ for MobileNet (as before), else
    pretrained_only_<model>/."""
    return runs_dir() / ("pretrained_only" if model == "mobilenet_v3" else f"pretrained_only_{model}")


class PretrainedTo200(torch.nn.Module):
    """An ImageNet-1K model, keeping only the scores of the 200 Tiny classes."""

    def __init__(self, pretrained=True, model="mobilenet_v3"):
        super().__init__()
        make, weights = PRETRAINED[model]
        self.net = make(weights=weights.DEFAULT if pretrained else None)
        self.register_buffer("keep", torch.tensor(TINY_IN_1K))

    def forward(self, x):
        return self.net(x)[:, self.keep]


def groups(df, col):
    return summarize(df, col)["per_group"] if col in df and df[col].nunique() > 0 else {}


def vizwiz_flags(df):
    """Accuracy for photos carrying each quality flag (a photo can carry several)."""
    out = {}
    for flag in FLAGS:
        has = df["flags"].str.split("|").apply(lambda fs, f=flag: f in fs)
        if has.any():
            out[flag] = {"accuracy": 100.0 * df.loc[has, "correct"].mean(), "n_images": int(has.sum())}
    return out


def check_vizwiz_not_in_training(index):
    """VizWiz test photos must never be in training: Tiny-ImageNet and ImageNet-ES hold no VizWiz photo at all, and
    row vizqa's VizWiz QA photos (vizwiz_qa.csv, if made) none of the test photos (baselines.vizwiz_qa also drops
    their near-copies by dHash)."""
    for name in ["tiny_imagenet", "imagenet_es"]:
        df = read_index(name, index)
        n = df.path.str.contains("VizWiz_", regex=False).sum()
        if n:
            raise SystemExit(f"{n} VizWiz photos found in {name}.csv: the VizWiz test would not be clean")
    try:
        qa = read_index("vizwiz_qa", index)
    except FileNotFoundError:
        return
    test_names = set(read_index("vizwiz_test", index).name)
    n = sum(Path(p).name in test_names for p in qa.path)
    if n:
        raise SystemExit(f"{n} VizWiz test photos found in vizwiz_qa.csv: the VizWiz test would not be clean")


def per_photo(frames):
    """All predictions, with path, label, prediction and correct as the first columns."""
    df = pd.concat(frames).rename(columns={"pred": "prediction"})
    first = ["path", "label", "prediction", "correct"]
    return df[first + [c for c in df.columns if c not in first]]


def run_tests(args, model, device, tf, out, suffix, classes="all"):
    """classes: the checkpoint's --classes; no_vizwiz scores ES on its 145 classes and refuses the VizWiz tests."""
    frames, summary = [], {}
    allowed = class_subset(classes, args.index)
    if allowed is not None:
        held = [t for t in args.tests.split(",") if ALIASES.get(t, t) in VIZWIZ]
        if held:
            raise SystemExit(f"{', '.join(held)}: this model was trained without the 55 VizWiz classes "
                             f"(--classes {classes}); test it on ES only")
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    for test in args.tests.split(","):
        test = ALIASES.get(test, test)
        if test in VIZWIZ:
            check_vizwiz_not_in_training(args.index)
            rows, shared = vizwiz_rows(args.index)
            if args.limit:
                rows = pd.Series(rows).sample(n=min(args.limit, len(rows)), random_state=0).tolist()
            ds = VizWizCls(rows, tf, args.downsample)
            allowed = shared if VIZWIZ[test] else None  # vizwiz_200: every one of the 200 classes may be picked
            df = predict(model, DataLoader(ds, **kw), device, allowed_classes=allowed)
            labels = df["labels"].str.split("|").apply(lambda ls: {int(x) for x in ls})
            df["correct"] = [p in ls for p, ls in zip(df["pred"], labels, strict=True)]
            summary[test] = {"overall": float(summarize(df)["overall"]), "n_images": len(df),
                             "n_classes": len(shared) if VIZWIZ[test] else NUM_CLASSES, "by_flag": vizwiz_flags(df)}
        elif test in TESTS:
            role, capture = TESTS[test]
            rows = es_rows(role, capture, args.index)
            if allowed is not None:
                rows = rows[rows.label.isin(allowed)]
            if args.limit:
                rows = rows.sample(n=min(args.limit, len(rows)), random_state=0)
            ds = ESIndexed(rows, tf, args.downsample)
            df = predict(model, DataLoader(ds, **kw), device, allowed_classes=allowed,
                         with_settings=test == UPPER_BOUND)
            summary[test] = {"overall": float(summarize(df)["overall"]), "n_images": len(df),
                             "by_light": groups(df, "light"), "by_setting": groups(df, "param")}
            if allowed is not None:
                summary[test].update(n_classes=len(allowed), classes=classes)
            if test == UPPER_BOUND:
                summary[test]["note"] = ("upper bound: the router read the real camera settings (f = 1, the teacher "
                                         "pass); not a result, never used for selection")
            if test == "es_tune":
                summary[test]["by_capture"] = groups(df, "capture")
        else:
            raise SystemExit(f"Unknown test {test!r}: use {', '.join([*TESTS, *VIZWIZ])}")
        df["test"] = test
        frames.append(df)
        print(f"{test:16s} {summary[test]['overall']:5.1f}%  ({len(df)} photos)", flush=True)
    per_photo(frames).to_csv(out / f"test_predictions{suffix}.csv", index=False)
    (out / f"test_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out / f'test_summary{suffix}.json'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="best.pt or model.pt from baselines.train")
    g.add_argument("--pretrained-only", action="store_true")
    p.add_argument("--model", default="mobilenet_v3", choices=sorted(PRETRAINED),
                   help="with --pretrained-only: which model (a checkpoint knows its own)")
    p.add_argument("--tests", default="es_test_auto,vizwiz",
                   help="comma-separated: es_test_auto, vizwiz, vizwiz_200 (all 200 classes), es_test_manual, "
                        "es_tune, and for an MoE whose router reads settings es_test_manual_settings "
                        "(the upper bound, f = 1)")
    p.add_argument("--limit", type=int, default=None, help="quick checks: N random photos per test")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--out-dir", default=None, help="where to save (default: next to the checkpoint)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--downsample", type=int, default=None, metavar="N",
                   help="first shrink each photo to NxN (e.g. 64, like Tiny-ImageNet), "
                        "then resize to --img-size; results get a _downN suffix")
    p.add_argument("--tag", default=None,
                   help="add _<tag> to the output file names, so earlier results are kept")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--no-download", action="store_true", help=argparse.SUPPRESS)  # tests: random weights
    args = p.parse_args(argv)

    device = pick_device(args.device)
    classes = "all"
    if args.pretrained_only:
        model, out = PretrainedTo200(not args.no_download, args.model), pretrained_dir(args.model)
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = build_model(ckpt["model"], pretrained=False, **ckpt.get("model_kwargs", {}))
        model.load_state_dict(ckpt["state_dict"])
        classes = ckpt.get("config", {}).get("classes", "all")
        if UPPER_BOUND in args.tests.split(","):
            cfg = ckpt.get("config", {})
            if ckpt["model"] not in SETTINGS_MODELS or cfg.get("moe_gates") == "fixed" \
                    or cfg.get("moe_settings") == "none":
                raise SystemExit(f"{UPPER_BOUND} needs a model that reads camera settings (an MoE whose router "
                                 "reads them, or ResNet-50 + FiLM)")
        out = Path(args.checkpoint).parent
    out = Path(args.out_dir) if args.out_dir else out
    out.mkdir(parents=True, exist_ok=True)

    tf = make_transform(args.img_size)
    suffix = ""
    if args.downsample:
        suffix = f"_down{args.downsample}"
        print(f"Downsampling every photo to {args.downsample}x{args.downsample} first")
    if args.tag:
        suffix += f"_{args.tag}"
    if args.pretrained_only and UPPER_BOUND in args.tests.split(","):
        raise SystemExit(f"{UPPER_BOUND} needs an MoE checkpoint")
    run_tests(args, model, device, tf, out, suffix, classes)


if __name__ == "__main__":
    main()
