"""gan_es only: three more checks on a generator checkpoint (last.pt or a snapshot).

    python -m generation.gan.extra_checks --config configs/generate/gan_es_v2.yaml
    python -m generation.gan.extra_checks --config configs/generate/gan_es_v2.yaml --checkpoint G_epoch08.pt

1. Overfitting: L1 between generated and real photos on a sample of train scenes and of tune scenes (never
   trained on). Tune/train ratio about 1.0-1.2 = generalises; well above = memorising.
2. "Do nothing": the same L1 (and FID, with torchmetrics[image]) for the clean original itself against the real
   photo. The GAN has to beat it to be adding anything.
3. Per-setting values: from evaluate's per-camera table for the same checkpoint, the median generated/real ratio
   of brightness, noise and sharpness, and how often generated is lower. Below 1 for noise and sharpness means
   the generated photos are smoother than real ones. Run evaluate first for this part.

Results go to model/extra_checks.json (extra_checks_G_epochNN.json for a snapshot).
"""

import argparse
import csv
import json
import statistics
import sys

import torch
from torch.utils.data import DataLoader, Subset

from camawaremoe.utils.device import pick_device

from .amp import Precision
from .common import checkpoint_tag, load_gan_config, model_dir, paired, read_index, resolve_checkpoint
from .data import PairedCaptures
from .evaluate import STATS
from .generate import load_generator


def check_role(G, prec, ds, n, batch, workers, dev, seed):
    """Generated-vs-real and clean-vs-real L1 (and FID) on n random pairs of a dataset."""
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    dl = DataLoader(Subset(ds, idx), batch_size=batch, num_workers=workers)
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid_gen = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        fid_clean = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
    except Exception:  # torchmetrics[image] not installed, or its weights unavailable
        fid_gen = fid_clean = None
    l1_gen = l1_clean = 0.0
    for clean, real, m in dl:
        clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
        with torch.no_grad(), prec.autocast():
            fake = G(clean, m).float()
        l1_gen += (fake - real).abs().mean((1, 2, 3)).sum().item()
        l1_clean += (clean - real).abs().mean((1, 2, 3)).sum().item()
        if fid_gen is not None:
            r01 = real * 0.5 + 0.5
            fid_gen.update(r01, real=True)
            fid_gen.update((fake * 0.5 + 0.5).clamp(0, 1), real=False)
            fid_clean.update(r01, real=True)
            fid_clean.update(clean * 0.5 + 0.5, real=False)
    out = {"n": len(idx), "l1_generated": l1_gen / len(idx), "l1_do_nothing": l1_clean / len(idx)}
    if fid_gen is not None and len(idx) > 1:
        out["fid_generated"] = fid_gen.compute().item()
        out["fid_do_nothing"] = fid_clean.compute().item()
    return out


def per_setting_summary(path):
    """Per measure: median generated/real ratio over cameras, and the share of cameras where generated is lower."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for s in STATS:
        ratios = [float(r[f"fake_{s}"]) / max(float(r[f"real_{s}"]), 1e-6) for r in rows]
        out[s] = {"median_ratio_generated_over_real": statistics.median(ratios),
                  "share_of_cameras_generated_lower": sum(x < 1 for x in ratios) / len(ratios)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--checkpoint", help="a snapshot in model/ (e.g. G_epoch08.pt) instead of last.pt")
    p.add_argument("--n", type=int, default=3000, help="pairs per role (at most)")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    if not paired(cfg):
        sys.exit("extra_checks is for the camera modes (gan_es, diff_es: paired data).")
    dev = pick_device(args.device)
    prec = Precision(dev)
    ckpt = resolve_checkpoint(cfg, args.checkpoint)
    G, res = load_generator(cfg, dev, ckpt)
    pairs = read_index(cfg, "es_pairs")
    results = {"checkpoint": ckpt.name}
    for role in ("train", "tune"):
        ds = PairedCaptures(pairs, role, res, flip=False, include_auto=cfg["train"]["include_auto"])
        if not len(ds):
            sys.exit(f"No {role} pairs in the index.")
        results[role] = check_role(G, prec, ds, min(args.n, len(ds)), args.batch, args.workers, dev, cfg["seed"])

    print(f"\n{ckpt.name}: generated vs real, and clean original vs real ('do nothing'):")
    for role in ("train", "tune"):
        r = results[role]
        fid = (f"   FID {r['fid_generated']:.2f} vs {r['fid_do_nothing']:.2f}" if "fid_generated" in r else "")
        print(f"  {role:5s} n={r['n']:5d}   L1 {r['l1_generated']:.4f} (do nothing {r['l1_do_nothing']:.4f}){fid}")
    results["tune_over_train_l1"] = results["tune"]["l1_generated"] / max(results["train"]["l1_generated"], 1e-9)
    print(f"Tune/train L1 ratio: {results['tune_over_train_l1']:.2f}  (about 1.0-1.2 = generalises; well above = "
          "memorising)")
    tune = results["tune"]
    print(f"GAN vs do-nothing L1 on tune: {tune['l1_generated']:.4f} vs {tune['l1_do_nothing']:.4f}"
          "  (lower is better; the GAN should win)")

    tag = checkpoint_tag(cfg, ckpt)
    table = model_dir(cfg) / f"eval_per_setting{tag}.csv"
    if table.exists():
        results["per_setting"] = per_setting_summary(table)
        print("Per-camera values (median generated/real ratio; 1.00 = matches real):")
        for s, v in results["per_setting"].items():
            print(f"  {s:10s} {v['median_ratio_generated_over_real']:.2f}   generated lower on "
                  f"{v['share_of_cameras_generated_lower']:.0%} of cameras")
        print("Below 1 for noise and sharpness = generated photos are smoother than real ones.")
    else:
        print(f"(No {table.name}: run evaluate{' --checkpoint ' + ckpt.name if tag else ''} for the per-camera part.)")
    out = model_dir(cfg) / f"extra_checks{tag}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
