"""Check generated images with an ImageNet-pretrained ResNet-50: does it see the intended class?

For every generated image, ResNet-50's scores over the 200 VizWiz classes are ranked, and the
true class's rank is recorded. A class whose images rarely reach the top-5 is being drawn in a
way that doesn't match ImageNet's idea of that class: fix its description and regenerate.

This is a diagnostic. Filtering the training set on ResNet-50 alone would keep only images it
already finds easy, so the CLIP filter stays the main filter.

    python -m generation.check_resnet --config configs/generate/schnell_i2i.yaml --pilot

Writes resnet_check.csv (per class) and resnet_check.jsonl (per image) next to the images.
First run downloads the torchvision weights (~100 MB).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from camawaremoe.classes import imagenet_indices, load_classes
from camawaremoe.utils.io import read_jsonl

from .common import load_generation_config, locate, run_dir


def true_class_ranks(logits, true_pos):
    """Rank (1 = best) of each row's true class among the 200 columns."""
    logits = np.asarray(logits)
    true_scores = logits[np.arange(len(true_pos)), true_pos]
    return (logits > true_scores[:, None]).sum(axis=1) + 1


def summarize(per_image):
    """per_image: [(class_name, rank)] -> {class: {"n", "top1", "top5"}} with rates in [0, 1]."""
    stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})
    for name, rank in per_image:
        s = stats[name]
        s["n"] += 1
        s["top1"] += rank == 1
        s["top5"] += rank <= 5
    return {k: {"n": v["n"], "top1": v["top1"] / v["n"], "top5": v["top5"] / v["n"]} for k, v in stats.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell_i2i.yaml)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--weights", default="IMAGENET1K_V1",
                   help="torchvision ResNet-50 weights: IMAGENET1K_V1 (classic) or IMAGENET1K_V2")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    import torch
    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    cfg = load_generation_config(args.config)
    out = run_dir(cfg, args.pilot)
    rows = [(r, path) for r in read_jsonl(out / "manifest.jsonl") for _, path in [locate(out, r)] if path]
    if not rows:
        sys.exit(f"No generated images found in {out}.")

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    weights = ResNet50_Weights[args.weights]
    model = resnet50(weights=weights).eval().to(device)
    preprocess = weights.transforms()
    cols = imagenet_indices()  # the 200 VizWiz classes, as columns of the 1000-way output
    pos = {idx: i for i, idx in enumerate(cols)}
    names = [c["name"] for c in load_classes()]

    per_image = []
    with open(out / "resnet_check.jsonl", "w") as f, torch.no_grad():
        for b in tqdm(range(0, len(rows), args.batch_size), desc="ResNet-50 check", unit="batch",
                      disable=not sys.stderr.isatty()):
            batch = rows[b:b + args.batch_size]
            x = torch.stack([preprocess(Image.open(path).convert("RGB")) for _, path in batch]).to(device)
            logits = model(x)[:, cols].float().cpu().numpy()
            ranks = true_class_ranks(logits, [pos[r["imagenet_idx"]] for r, _ in batch])
            for (r, _), rank, row_logits in zip(batch, ranks, logits, strict=True):
                per_image.append((r["class"], int(rank)))
                f.write(json.dumps({"id": r["id"], "class": r["class"], "rank": int(rank),
                                    "predicted": names[int(row_logits.argmax())]}) + "\n")

    stats = summarize(per_image)
    with open(out / "resnet_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "images", "top1", "top5"])
        for name, s in sorted(stats.items(), key=lambda kv: kv[1]["top5"]):
            w.writerow([name, s["n"], round(s["top1"], 3), round(s["top5"], 3)])

    n = len(per_image)
    top1 = sum(r == 1 for _, r in per_image) / n
    top5 = sum(r <= 5 for _, r in per_image) / n
    print(f"\nResNet-50 ({args.weights}) on {n} images: top-1 {top1:.1%}, top-5 {top5:.1%} (over the 200 classes)")
    print("Hardest classes (lowest top-5):")
    for name, s in sorted(stats.items(), key=lambda kv: kv[1]["top5"])[:15]:
        print(f"  {name:22s} top-5 {s['top5']:.0%}  top-1 {s['top1']:.0%}  ({s['n']} images)")
    print(f"\nWrote {out / 'resnet_check.csv'} and {out / 'resnet_check.jsonl'}")


if __name__ == "__main__":
    main()
