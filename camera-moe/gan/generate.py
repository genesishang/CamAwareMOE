"""Generator 1 output: turn clean Tiny-ImageNet images into ImageNet-ES-style photos.

    python -m gan.generate --ckpt runs/gan/last.pt --variants 2 --settings mix --out data/synth_es

--settings
  grid     one of the 64 training settings, at random (settings recorded)
  uniform  log-uniform within the training ranges (settings recorded; more variety)
  auto     auto-exposure style (no settings, like real auto-exposure photos)
  mix      auto with probability --p-auto, otherwise grid (default)

Writes one JPEG per image and index_<role>.csv with path, wnid, label, role, source, capture,
light, iso, shutter, aperture, has_settings. Settings columns are empty for auto images.
"""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF

import config as C
import meta as M
from gan.amp import Precision
from gan.data import COND_DIM, gan_cond, load_rgb
from gan.models import Generator


def sample_condition(rng, mode, p_auto):
    g = M.GRIDS["es-val"]
    light = rng.choice(["l1", "l5"])
    if mode == "auto" or (mode == "mix" and rng.random() < p_auto):
        return dict(capture="auto", light=light, iso=None, shutter=None, aperture=None)
    if mode == "uniform":
        lu = lambda v: 2 ** rng.uniform(math.log2(min(v)), math.log2(max(v)))
        iso, t, n = lu(g["iso"]), lu(g["shutter"]), lu(g["aperture"])
    else:  # grid / mix
        iso, t, n = rng.choice(g["iso"]), rng.choice(g["shutter"]), rng.choice(g["aperture"])
    return dict(capture="manual", light=light, iso=iso, shutter=t, aperture=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=str(C.TINY_INDEX))
    ap.add_argument("--role", default="train", choices=["train", "tune"])
    ap.add_argument("--variants", type=int, default=1, help="synthetic photos per clean image")
    ap.add_argument("--settings", default="mix", choices=["grid", "uniform", "auto", "mix"])
    ap.add_argument("--p-auto", type=float, default=0.25)
    ap.add_argument("--out", default="data/synth_es")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clean images (testing)")
    ap.add_argument("--per-class", type=int, default=0, help="random N clean images per class (0 = all)")
    ap.add_argument("--part", type=int, default=0, help="with --per-class: which disjoint slice (0, 1, 2, ...)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    prec = Precision(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    res = ck["args"]["res"]
    G = Generator(meta_dim=ck.get("cond_dim", COND_DIM)).to(dev).eval()
    G.load_state_dict(ck["G"])

    df = pd.read_csv(args.index)
    df = df[df.role == args.role].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    if args.per_class:
        # shuffle within each class (fixed seed), then take slice --part: parts 0,1,2 are disjoint
        df = df.sample(frac=1, random_state=0)
        k = df.groupby("wnid").cumcount()
        df = df[(k >= args.part * args.per_class) & (k < (args.part + 1) * args.per_class)]
        df = df.sort_values("path").reset_index(drop=True)
    out = Path(args.out)
    jobs = [(r, v) for r in df.itertuples(index=False) for v in range(args.variants)]
    rows = []
    for s in range(0, len(jobs), args.batch):
        chunk = jobs[s:s + args.batch]
        clean = torch.stack([load_rgb(r.path, res, crop=False) for r, _ in chunk]).to(dev)
        conds = [sample_condition(rng, args.settings, args.p_auto) for _ in chunk]
        m = torch.from_numpy(np.stack([
            gan_cond(c["iso"], c["shutter"], c["aperture"], c["light"], c["capture"] == "auto")
            for c in conds])).to(dev)
        with torch.no_grad(), prec.autocast():
            fake = G(clean, m).float() * 0.5 + 0.5
        for (r, v), c, img in zip(chunk, conds, fake):
            p = out / r.wnid / f"{Path(r.path).stem}_v{v}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            TF.to_pil_image(img.clamp(0, 1)).save(p, quality=95)
            rows.append(dict(path=str(p), wnid=r.wnid, label=r.label, role=args.role, source="gan_es",
                             has_settings=c["capture"] == "manual", **c))
        print(f"{min(s + args.batch, len(jobs))}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).to_csv(out / f"index_{args.role}.csv", index=False)
    print(f"wrote {len(rows)} images and {out / f'index_{args.role}.csv'}")


if __name__ == "__main__":
    main()
