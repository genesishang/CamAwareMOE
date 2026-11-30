"""gan_es only: how close are the generator's photos to real ones of held-out scenes?

    python -m generation.gan.evaluate --config configs/generate/gan_es_v2.yaml

Uses the tune scenes (never seen in GAN training). For each real photo the generator gets the same
clean original and the same camera, so real and generated compare directly. Reports, per camera
(light + settings, or light + auto):
  brightness (mean intensity), noise (std of the high-frequency residual), sharpness (Laplacian variance)
for real vs generated, how well they track each other across cameras (correlation), the paired L1
error, and FID / KID if torchmetrics[image] is installed. The table goes to model/eval_per_setting.csv
(eval_per_setting_G_epochNN.csv with --checkpoint G_epochNN.pt).
"""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from camawaremoe.utils.device import pick_device

from .common import checkpoint_tag, load_gan_config, model_dir, paired, read_index, resolve_checkpoint
from .data import PairedCaptures
from .generate import load_generator

LAPLACE = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
STATS = ("brightness", "noise", "sharpness")


def stats(x):
    """x in [0, 1], B x 3 x H x W -> (brightness, noise, sharpness), each of shape B."""
    gray = x.mean(1, keepdim=True)
    blur = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), 3, 1)
    lap = F.conv2d(gray, LAPLACE.to(x.device))
    return gray.mean((1, 2, 3)), (gray - blur).flatten(1).std(1), lap.flatten(1).var(1)


def camera_key(r):
    if r["mode"] == "auto_exposure":
        return f"{r['light']} auto"
    return f"{r['light']} iso{r['iso']} t{r['shutter_s']:.4f} f{r['aperture']:g}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="only the first N tune photos (quick checks)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--checkpoint", help="a snapshot in model/ (e.g. G_epoch08.pt) instead of last.pt")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    if not paired(cfg):
        sys.exit("evaluate is for the camera modes (gan_es, diff_es); use generation.gan.realism for the VizWiz ones.")
    dev = pick_device(args.device)
    ckpt = resolve_checkpoint(cfg, args.checkpoint)
    G, res = load_generator(cfg, dev, ckpt)
    ds = PairedCaptures(read_index(cfg, "es_pairs"), "tune", res, flip=False,
                        include_auto=cfg["train"]["include_auto"])
    if args.limit:
        ds.rows = ds.rows[:args.limit]
    if not len(ds):
        sys.exit("No tune pairs to evaluate on.")
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)  # unshuffled: rows stay aligned

    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        kid = KernelInceptionDistance(subset_size=min(1000, len(ds)), normalize=True).to(dev)
    except Exception as e:  # torchmetrics[image] not installed, or its weights unavailable
        print(f"FID/KID skipped ({e.__class__.__name__}): uv pip install 'torchmetrics[image]'")
        fid = kid = None

    per = {"real": [], "fake": []}
    l1_sum, n = 0.0, 0
    for clean, real, m in dl:
        clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
        with torch.no_grad():
            fake = G(clean, m)
        r01, f01 = real * 0.5 + 0.5, (fake * 0.5 + 0.5).clamp(0, 1)
        l1_sum += (fake - real).abs().mean((1, 2, 3)).sum().item()
        n += len(real)
        for kind, x in (("real", r01), ("fake", f01)):
            per[kind] += list(zip(*(s.tolist() for s in stats(x)), strict=True))
        if fid is not None:
            for metric in (fid, kid):
                metric.update(r01, real=True)
                metric.update(f01, real=False)

    groups = defaultdict(lambda: {"real": [], "fake": []})
    for r, real_s, fake_s in zip(ds.rows[:n], per["real"], per["fake"], strict=True):
        groups[camera_key(r)]["real"].append(real_s)
        groups[camera_key(r)]["fake"].append(fake_s)
    table = []
    for key in sorted(groups):
        row = {"camera": key, "n": len(groups[key]["real"])}
        for kind in ("real", "fake"):
            means = np.mean(groups[key][kind], axis=0)
            row.update({f"{kind}_{s}": float(v) for s, v in zip(STATS, means, strict=True)})
        table.append(row)
    out = model_dir(cfg) / f"eval_per_setting{checkpoint_tag(cfg, ckpt)}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    print(f"\nPaired L1 (generated vs real, [-1, 1] scale): {l1_sum / n:.4f} on {n} held-out photos")
    print("Correlation across cameras between real and generated (1.0 = tracks perfectly):")
    for s in STATS:
        real_v, fake_v = [r[f"real_{s}"] for r in table], [r[f"fake_{s}"] for r in table]
        with np.errstate(invalid="ignore", divide="ignore"):  # nan when one side doesn't vary
            corr = np.corrcoef(real_v, fake_v)[0, 1] if len(table) > 1 else float("nan")
        print(f"  {s:10s} {corr:.3f}")
    if fid is not None:
        kid_mean, kid_std = kid.compute()
        print(f"FID {fid.compute().item():.2f}   KID {kid_mean.item():.4f} ± {kid_std.item():.4f}  (lower is better)")
    print(f"Per-camera table: {out}")


if __name__ == "__main__":
    main()
