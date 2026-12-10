"""VizWiz QA photos with a teacher's labels, for row vizqa (EXPERIMENT_CHOICES.md 18).

    python -m baselines.vizwiz_qa                 # once, after scripts/download_vizwiz.sh (the plan runs it)
    python -m baselines.vizwiz_qa --limit 500     # a quick look

The photos: every VizWiz photo (train / val / test images of the VQA dataset) minus every VizWiz-Classification
photo, by name and by dHash (<= 6 bits: the retakes blind users often take of the same thing); the same rule and
the same code as the CycleGAN's vizwiz_pool (generation.gan.index.vizwiz_rows, configs/generate/cyclegan_vizwiz.yaml).
So no photo we test on, or a near-copy of one, is ever trained on. The pool's tune share (5%) is kept apart, as there.

The labels: VizWiz QA photos have questions and answers, no class. An untouched ImageNet-1K ResNet-152 (torchvision's
weights, never trained on anything of ours) looks at each photo; the photo is kept when its top-1 over all 1,000
ImageNet classes is one of the 200 Tiny classes, with probability >= 0.5 (--threshold; fixed before any run, never
tuned: tuning it on VizWiz-Classification would leak the test set). Its label is that Tiny class. Photos whose top-1
is another ImageNet class, or below the threshold, are dropped: most VizWiz photos show packages, screens and
documents, which aren't Tiny classes, so expect a small share kept.

Writes into the index folder (<data root>/baselines/index/):
    vizwiz_qa.csv      the kept photos: path, label, wnid, teacher_prob, role (train / tune); what baselines.train
                       --train-data vizqa reads (role train)
    vizwiz_qa_all.csv  every pool photo with the teacher's top-1 (imagenet_class, imagenet_wnid, teacher_prob) and
                       kept, so the choice can be checked
    vizwiz_qa.json     the counts: pool, kept, per role, classes covered, the threshold and the teacher
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from camawaremoe.utils.device import pick_device
from camawaremoe.utils.paths import REPO_ROOT, resolve_data_path

from .classes import IMAGENET_1K_WNIDS, TINY_IN_1K, TINY_WNIDS
from .common import index_dir

POOL_CONFIG = REPO_ROOT / "configs" / "generate" / "cyclegan_vizwiz.yaml"
THRESHOLD = 0.5
TEACHER = "resnet152 (torchvision ImageNet-1K weights)"
CSV, ALL_CSV, SUMMARY = "vizwiz_qa.csv", "vizwiz_qa_all.csv", "vizwiz_qa.json"
IN1K_TO_TINY = {k: t for t, k in enumerate(TINY_IN_1K)}   # ImageNet output -> Tiny class


def pool(workers, config=POOL_CONFIG):
    """[{path (under the data root), role}]: VizWiz minus every VizWiz-Classification photo and its near-copies."""
    from generation.gan.common import load_gan_config
    from generation.gan.index import vizwiz_rows
    rows, _ = vizwiz_rows(load_gan_config(str(config)), workers)
    return rows


class Photos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(resolve_data_path(self.paths[i])).convert("RGB")), i


def teacher(pretrained=True):
    """(model, transform): the ImageNet-1K ResNet-152, with the transform its weights were made with."""
    weights = models.ResNet152_Weights.DEFAULT
    return models.resnet152(weights=weights if pretrained else None).eval(), weights.transforms()


@torch.no_grad()
def top1(model, transform, paths, device, batch_size=64, workers=4):
    """(ImageNet class, probability) of each photo's top-1 over the 1,000 ImageNet classes."""
    model.to(device)
    cls, prob = [0] * len(paths), [0.0] * len(paths)
    for x, idx in DataLoader(Photos(paths, transform), batch_size=batch_size, num_workers=workers):
        p = torch.softmax(model(x.to(device)), 1)
        best, k = p.max(1)
        for i, b, c in zip(idx.tolist(), best.tolist(), k.tolist(), strict=True):
            cls[i], prob[i] = c, b
    return cls, prob


def label(rows, cls, prob, threshold=THRESHOLD):
    """(all photos with the teacher's answer and kept, the kept ones with their Tiny label)."""
    df = pd.DataFrame(rows)
    df["imagenet_class"], df["teacher_prob"] = cls, [round(p, 4) for p in prob]
    df["imagenet_wnid"] = [IMAGENET_1K_WNIDS[c] for c in cls]
    tiny = [IN1K_TO_TINY.get(c, -1) for c in cls]
    df["kept"] = [t >= 0 and p >= threshold for t, p in zip(tiny, prob, strict=True)]
    kept = df[df.kept].copy()
    kept["label"] = [IN1K_TO_TINY[c] for c in kept.imagenet_class]
    kept["wnid"] = [TINY_WNIDS[t] for t in kept.label]
    return df, kept[["path", "label", "wnid", "teacher_prob", "role"]].reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threshold", type=float, default=THRESHOLD, help="the teacher's probability to keep a photo")
    p.add_argument("--pool-config", default=str(POOL_CONFIG), help="the VizWiz pool's rules (a CycleGAN config)")
    p.add_argument("--index", help="index folder to write into (default: <data root>/baselines/index)")
    p.add_argument("--limit", type=int, default=0, help="only the first N pool photos (quick checks)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--no-download", action="store_true", help=argparse.SUPPRESS)  # tests: random weights
    args = p.parse_args(argv)
    if not 0 < args.threshold <= 1:
        p.error("--threshold must be in (0, 1]")

    rows = pool(args.workers, args.pool_config)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        sys.exit("No VizWiz photos left in the pool: run scripts/download_vizwiz.sh first.")
    model, transform = teacher(not args.no_download)
    cls, prob = top1(model, transform, [r["path"] for r in rows], pick_device(args.device), args.batch_size,
                     args.workers)
    every, kept = label(rows, cls, prob, args.threshold)

    out = index_dir(args.index)
    out.mkdir(parents=True, exist_ok=True)
    every.to_csv(out / ALL_CSV, index=False)
    kept.to_csv(out / CSV, index=False)
    summary = {"pool": len(every), "kept": len(kept), "kept_share": round(len(kept) / len(every), 4),
               "by_role": {k: int(v) for k, v in kept.role.value_counts().items()},
               "classes": int(kept.label.nunique()), "threshold": args.threshold, "teacher": TEACHER,
               "pool_rules": Path(args.pool_config).name, "limit": args.limit or None}
    (out / SUMMARY).write_text(json.dumps(summary, indent=2))
    print(f"VizWiz QA: {summary['pool']} pool photos, {summary['kept']} kept ({summary['kept_share']:.1%}; "
          f"teacher top-1 a Tiny class with p >= {args.threshold}), {summary['classes']} of 200 classes; "
          f"wrote {out / CSV}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
