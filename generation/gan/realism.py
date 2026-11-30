"""Real or generated: can a small classifier tell a run's images from real photos?

    python -m generation.gan.realism --config configs/generate/gan_es_v2.yaml

Real side: camera modes (gan_es, diff_es): ImageNet-ES photos of the tune scenes; VizWiz modes (cyclegan,
diff_vizwiz): the held-out (tune) VizWiz photos.
Neither was seen in GAN training. Generated side: the run's images (after generate).

Trains a small CNN on a balanced set and reports AUC (and accuracy) on held-out images: AUC ~0.5 means
it can't tell them apart (realistic), ~1.0 means the generated ones are easy to spot. Both sides get the
same resizing and JPEG re-encoding, so file format alone can't give them away. It can still pick up
content differences (ImageNet-ES scenes vs Tiny ImageNet images), so compare methods against each other
rather than reading one number alone. The result goes to model/realism.json (a --per-class part's to its
own folder; pass the same --per-class / --part as generate).
"""

import argparse
import io
import json
import random
import sys

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from camawaremoe.utils.device import pick_device
from camawaremoe.utils.io import read_jsonl

from .common import (
    add_part_args,
    apply_part_args,
    images_dir,
    load_gan_config,
    model_dir,
    paired,
    part_suffix,
    read_index,
)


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
        img.save(buf, "JPEG", quality=90)  # the same compression for real and generated
        return self.to(Image.open(buf).convert("RGB")), torch.tensor(y, dtype=torch.float32)


def small_cnn():
    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), *block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))


def auc(scores, labels):
    """Area under the ROC curve (rank-sum form)."""
    pairs = sorted(zip(scores, labels, strict=True))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")  # undefined with only one kind of image
    rank_sum = sum(i + 1 for i, (_, y) in enumerate(pairs) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def real_and_fake(cfg):
    if paired(cfg):
        real = [r["path"] for r in read_index(cfg, "es_pairs") if r["role"] == "tune"]
    else:
        real = [r["path"] for r in read_index(cfg, "vizwiz_pool") if r["role"] == "tune"]
    out = images_dir(cfg)
    fake = [str(out / r["file"]) for r in read_jsonl(out / "metadata.jsonl")]
    if not fake:
        sys.exit(f"No generated images in {out}: run python -m generation.gan.generate first.")
    return real, fake


def probe(real, fake, res, epochs, n_max, seed=0, device=None, workers=4, log=print):
    """Train the probe on up to n_max images per side (paths), 80/20 per side; returns the per-epoch
    history (accuracy and AUC on the held-out 20%) and n, the images per side used."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    n = min(n_max, len(real), len(fake))
    if n < 5:
        sys.exit(f"Too few images to compare ({len(real)} real, {len(fake)} generated).")
    cut = int(0.8 * n)  # 80/20 on each side, so both kinds are always in the test set
    real_pick, fake_pick = [(p, 0) for p in rng.sample(real, n)], [(p, 1) for p in rng.sample(fake, n)]
    train_items, test_items = real_pick[:cut] + fake_pick[:cut], real_pick[cut:] + fake_pick[cut:]
    rng.shuffle(train_items)
    dev = pick_device(device)
    tr = DataLoader(Probe(train_items, res), batch_size=64, shuffle=True, num_workers=workers)
    te = DataLoader(Probe(test_items, res), batch_size=128, num_workers=workers)
    log(f"{n} real + {n} generated images; train {len(train_items)}, test {len(test_items)}")

    net = small_cnn().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    history = []
    for ep in range(epochs):
        net.train()
        for x, y in tr:
            if len(x) < 2:  # BatchNorm needs more than one image
                continue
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
        acc = sum((s > 0.5) == bool(lab) for s, lab in zip(scores, labels, strict=True)) / len(labels)
        history.append({"epoch": ep + 1, "accuracy": acc, "auc": auc(scores, labels)})
        log(f"epoch {ep + 1}: held-out accuracy {acc:.3f}   AUC {history[-1]['auc']:.3f}")
    return n, history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--n", type=int, help="images per side, at most (default: the config's realism.n)")
    p.add_argument("--epochs", type=int, help="default: the config's realism.epochs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    add_part_args(p)
    args = p.parse_args(argv)

    cfg = apply_part_args(load_gan_config(args.config), args)
    rcfg = cfg["realism"]
    real, fake = real_and_fake(cfg)
    n, history = probe(real, fake, rcfg["res"], args.epochs or rcfg["epochs"], args.n or rcfg["n"],
                       cfg["seed"], args.device, args.workers)
    out = (images_dir(cfg) if part_suffix(cfg) else model_dir(cfg)) / "realism.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": n, "history": history}, indent=1))
    print("Use AUC (accuracy depends on a 0.5 cut-off that may be off early in training): "
          f"~0.5 = indistinguishable from real, ~1.0 = easy to spot. Saved {out}.")


if __name__ == "__main__":
    main()
