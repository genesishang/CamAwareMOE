"""gan_es only: run before training. Answers two questions about ImageNet-ES:

1. Do photos line up with their clean original? The L1 loss compares them pixel by pixel, so a large
   offset or crop mismatch would make the generator blur everything. Look at the grid: top row clean
   originals, bottom row photos.
2. Which light folder (l1 or l5) is "lights on"? The brighter one. generation.gan.settings assumes l1.

    python -m generation.gan.check_pairs --config configs/generate/gan_es_v2.yaml

The grid goes to model/check_pairs.png.
"""

import argparse
import random
import statistics
import sys
from collections import defaultdict

import torch
from torchvision.utils import save_image

from .common import load_gan_config, model_dir, paired, read_index
from .data import load_rgb


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--n", type=int, default=8, help="pairs in the grid")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    if not paired(cfg):
        sys.exit("check_pairs is for the camera modes (gan_es, diff_es: paired ImageNet-ES data).")
    rng = random.Random(0)
    man = [r for r in read_index(cfg, "es_pairs") if r["role"] == "train" and r["mode"] == "param_control"]
    if not man:
        sys.exit("No param_control training photos in the index.")

    by_light = defaultdict(list)
    for r in man:
        by_light[r["light"]].append(r)
    print("Mean brightness by light folder (brighter = lights on):")
    for light, rows in sorted(by_light.items()):
        sample = rng.sample(rows, min(200, len(rows)))
        print(f"  {light}  {statistics.mean(load_rgb(r['path'], 64).mean().item() * 0.5 + 0.5 for r in sample):.3f}")

    # Alignment: a typical exposure with lights on, so content is visible but not blown out.
    lit = by_light.get("l1") or man
    exposure = {id(r): r["iso"] * r["shutter_s"] / r["aperture"] ** 2 for r in lit}
    middle = statistics.median(exposure.values())
    param = min(lit, key=lambda r: abs(exposure[id(r)] - middle))["param"]
    shots = list({r["source_image"]: r for r in lit if r["param"] == param}.values())
    s = shots[0]
    print(f"Showing setting param_{param}: ISO {s['iso']}, shutter {s['shutter_s']:.4f}s, f/{s['aperture']:g}, "
          f"light {s['light']}")
    shots = rng.sample(shots, min(args.n, len(shots)))
    refs = torch.stack([load_rgb(r["ref_path"], args.res) for r in shots])  # cropped like the photos
    photos = torch.stack([load_rgb(r["path"], args.res) for r in shots])
    out = model_dir(cfg) / "check_pairs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([refs, photos]) * 0.5 + 0.5, out, nrow=len(shots))
    print(f"Saved {out}: top = clean original, bottom = photo. They should line up.")


if __name__ == "__main__":
    main()
