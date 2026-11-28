"""Real-vs-synthetic test: can a small classifier tell generated photos from real ones?

    # Generator 1: real ImageNet-ES photos of tuning scenes vs. synthetic tune images
    python -m gan.realism_probe --real data/index/imagenet_es.csv --real-query "role == 'tune'" \
        --fake data/synth_es/index_tune.csv
    # Generator 2: held-out real VizWiz photos vs. synthetic VizWiz-style images
    python -m gan.realism_probe --real data/index/vizwiz_pool.csv --real-query "role == 'tune'" \
        --fake data/synth_vizwiz/index_tune.csv

Trains a small CNN on a balanced set, tests on held-out images, and reports AUC (and accuracy):
AUC about 0.5 means it can't tell them apart (realistic); near 1.0 means the fakes are easy to spot.
Use it to compare augmentation methods on the same footing.

Both sets go through identical processing (resize, crop, JPEG re-encoding at the same quality),
so the probe can't win on file-format differences alone.
"""
import argparse
import io
import random

import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import config as C


class Probe(Dataset):
    def __init__(self, items, res):
        self.items = items
        self.tf = T.Compose([T.Resize(res, antialias=True), T.CenterCrop(res)])
        self.to = T.ToTensor()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = self.tf(Image.open(path).convert("RGB"))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)  # same compression for real and fake
        return self.to(Image.open(buf).convert("RGB")), torch.tensor(y, dtype=torch.float32)


def small_cnn():
    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), *block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))


def auc(scores, labels):
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    rank_sum = sum(i + 1 for i, (_, y) in enumerate(pairs) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / max(1, pos * neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="CSV with a path column")
    ap.add_argument("--fake", required=True, help="CSV with a path column")
    ap.add_argument("--real-query", default="", help='pandas filter, e.g. "role == \'tune\'"')
    ap.add_argument("--fake-query", default="")
    ap.add_argument("--n", type=int, default=4000, help="images per class (at most)")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rng = random.Random(C.SEED)
    torch.manual_seed(C.SEED)

    def paths(csv, q):
        df = pd.read_csv(csv)
        return (df.query(q) if q else df).path.tolist()

    real, fake = paths(args.real, args.real_query), paths(args.fake, args.fake_query)
    n = min(args.n, len(real), len(fake))
    items = [(p, 0) for p in rng.sample(real, n)] + [(p, 1) for p in rng.sample(fake, n)]
    rng.shuffle(items)
    cut = int(0.8 * len(items))
    dev = torch.device(args.device)
    tr = DataLoader(Probe(items[:cut], args.res), batch_size=64, shuffle=True, num_workers=args.workers)
    te = DataLoader(Probe(items[cut:], args.res), batch_size=128, num_workers=args.workers)
    print(f"{n} real + {n} synthetic images; train {cut}, test {len(items) - cut}")

    net = small_cnn().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(args.epochs):
        net.train()
        for x, y in tr:
            loss = nn.functional.binary_cross_entropy_with_logits(net(x.to(dev)).squeeze(1), y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        scores, labels = [], []
        with torch.no_grad():
            for x, y in te:
                scores += net(x.to(dev)).squeeze(1).sigmoid().cpu().tolist()
                labels += y.int().tolist()
        acc = sum((s > 0.5) == bool(l) for s, l in zip(scores, labels)) / len(labels)
        print(f"epoch {ep + 1}: held-out accuracy {acc:.3f}   AUC {auc(scores, labels):.3f}")
    print("Interpretation (use AUC; accuracy depends on a 0.5 cutoff that may be off early in training):\n"
          "  AUC ~0.5 = indistinguishable from real; ~1.0 = easy to spot as synthetic.")


if __name__ == "__main__":
    main()
