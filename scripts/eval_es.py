"""Test a trained model (or the untouched pretrained MobileNet) on ImageNet-ES.

    # pretrained MobileNetV3, no training at all (the "pretrained only" row)
    python scripts/eval_es.py --pretrained-only

    # a model from train_baseline.py
    python scripts/eval_es.py --checkpoint results/mobilenet_v3_flaws/model.pt

By default it tests every ImageNet-ES folder it finds under --es-root:
    es-test/auto_exposure   headline test (camera picked its own settings)
    es-test/param_control   manual settings, test scenes
    es-val/param_control    manual settings, our training scenes (only a
                            sanity check here, since the baseline does not
                            train on them)
With the 100-photo sample these numbers are rough; on the full data they
are the real results.

Writes, next to the checkpoint (or in results/pretrained_only/):
    es_predictions.csv   one row per photo: label, prediction, light, setting...
    es_summary.json      accuracy per folder, per light and per setting

    # shrink photos to 64x64 first, like the Tiny-ImageNet training images
    python scripts/eval_es.py --checkpoint results/mobilenet_v3_clean/model.pt --downsample 64
    -> es_predictions_down64.csv, es_summary_down64.json (originals are kept)
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import models as tv_models
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from class_names import TINY_IN_1K  # noqa: E402
from data import ImageNetES, collate, make_transform  # noqa: E402
from evaluate import predict, summarize  # noqa: E402
from models import build_model  # noqa: E402

FOLDERS = [("es-test", "auto_exposure"), ("es-test", "param_control"), ("es-val", "param_control")]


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


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="model.pt from train_baseline.py")
    g.add_argument("--pretrained-only", action="store_true")
    p.add_argument("--es-root", default=str(ROOT / "data" / "imagenet_es_sample" / "ImageNet-ES"))
    p.add_argument("--es-repo", default=str(ROOT / "data" / "imagenet-es-repo"),
                   help="cloned ImageNet-ES GitHub repo (for the settings of manual photos)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--downsample", type=int, default=None, metavar="N",
                   help="first shrink each photo to NxN (e.g. 64, like Tiny-ImageNet), "
                        "then resize to --img-size; results get a _downN suffix")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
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
    out.mkdir(parents=True, exist_ok=True)

    tf = make_transform(args.img_size)
    suffix = ""
    if args.downsample:
        # Match the training images: Tiny-ImageNet is 64x64, upscaled to img_size.
        tf = transforms.Compose([transforms.Resize((args.downsample, args.downsample), antialias=True), tf])
        suffix = f"_down{args.downsample}"
        print(f"Downsampling every photo to {args.downsample}x{args.downsample} first")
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
    import pandas as pd
    pd.concat(frames).to_csv(out / f"es_predictions{suffix}.csv", index=False)
    (out / f"es_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out / f'es_summary{suffix}.json'}")


if __name__ == "__main__":
    main()
