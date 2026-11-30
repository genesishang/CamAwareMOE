"""diff_vizwiz: pick the img2img strength by eye before the full run.

    python -m generation.diffusion.sweep --config configs/generate/diff_vizwiz.yaml
    python -m generation.diffusion.sweep --config ... --strengths 0.3,0.45,0.6 --n 20

Takes --n Tiny ImageNet train photos spread over the classes and runs img2img with the trained LoRA at each
strength. Writes model/strength_sweep.png: one row per photo, columns the photo, then one per strength (left to
right), all at generate.res. Too low a strength gives a blurry upscale with no VizWiz look; too high redraws the
object and breaks the label. Put the chosen value in the config's generate.strength (a new config if images were
already made with the old one).
"""

import argparse
import sys

import torch
from torchvision.utils import save_image

from camawaremoe.utils.device import pick_device
from generation.gan.amp import Precision
from generation.gan.common import load_gan_config, model_dir, resolve_checkpoint
from generation.gan.data import load_clean

from .vizwiz import load_img2img, sample_sources


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a diff_vizwiz config")
    p.add_argument("--strengths", default="0.3,0.45,0.6")
    p.add_argument("--n", type=int, default=20, help="photos (rows)")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--checkpoint", help="default: last.pt")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--out", help="default: model/strength_sweep.png")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    if cfg["mode"] != "diff_vizwiz":
        sys.exit("sweep is for diff_vizwiz configs (img2img strength).")
    strengths = [float(s) for s in args.strengths.split(",")]
    dev = pick_device(args.device)
    prec = Precision(dev)
    torch.manual_seed(cfg["seed"])
    G, res = load_img2img(cfg, dev, resolve_checkpoint(cfg, args.checkpoint))
    shows = sample_sources(cfg, args.n)
    rows = []
    for s in range(0, len(shows), args.batch):
        chunk = shows[s:s + args.batch]
        clean = torch.stack([load_clean(path, res) for path, _ in chunk]).to(dev)
        prompts = [cfg["generate"]["prompt"].format(name=name) for _, name in chunk]
        cols = [clean]
        for strength in strengths:
            with torch.no_grad(), prec.autocast():
                cols.append(G(clean, prompts, strength=strength))
        rows += [torch.stack([c[i] for c in cols]) for i in range(len(chunk))]
    out = model_dir(cfg) / "strength_sweep.png" if not args.out else args.out
    save_image(torch.cat(rows).float() * 0.5 + 0.5, out, nrow=1 + len(strengths))
    print(f"Saved {out}: {len(shows)} photos; columns: photo, then strength {', '.join(map(str, strengths))}.")
    print("Classes, top to bottom: " + ", ".join(name for _, name in shows))


if __name__ == "__main__":
    main()
