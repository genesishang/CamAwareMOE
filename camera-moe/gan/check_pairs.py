"""Run this before training the GAN. It answers two open questions about ImageNet-ES:

1. Do captures line up with their clean reference image? The GAN's L1 loss compares them
   pixel by pixel, so a large offset or crop mismatch would make it blur everything.
   Look at the saved grid: top row clean references, bottom row the captures.
2. Which light folder (l1 or l5) is "lights on"? The brighter one is.

    python -m gan.check_pairs
"""
import argparse
import os

import pandas as pd
import torch
from torchvision.utils import save_image

import config as C
from gan.data import load_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(C.ES_INDEX))
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="runs/check_pairs.png")
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    man = df[(df.role == "train") & (df.capture == "manual")]

    # 2. Brightness by light folder, on a sample of photos.
    sample = pd.concat([g.sample(min(200, len(g)), random_state=0) for _, g in man.groupby("light")])
    sample["brightness"] = [load_rgb(p, 64).mean().item() * 0.5 + 0.5 for p in sample.path]
    print("Mean brightness by light folder (brighter = lights on):")
    print(sample.groupby("light").brightness.mean().round(3).to_string())

    # 1. Alignment: a typical exposure with lights on, so content is visible but not blown out.
    man = man.assign(exp=man.iso * man.shutter / man.aperture ** 2)
    lit = man[man.light == "l1"]
    k = lit.loc[(lit.exp - lit.exp.median()).abs().idxmin(), "param_k"]
    s = lit[lit.param_k == k].iloc[0]
    print(f"Showing setting param_{k}: ISO {int(s.iso)}, shutter {s.shutter:.4f}s, f/{s.aperture}, lights on")
    bright = lit[lit.param_k == k].drop_duplicates("scene_id").sample(args.n, random_state=0)
    refs = torch.stack([load_rgb(p, args.res, crop=False) for p in bright.ref_path])
    caps = torch.stack([load_rgb(p, args.res) for p in bright.path])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_image(torch.cat([refs, caps]) * 0.5 + 0.5, args.out, nrow=args.n)
    print(f"Saved {args.out}: top = clean reference, bottom = capture. They should line up.")


if __name__ == "__main__":
    main()
