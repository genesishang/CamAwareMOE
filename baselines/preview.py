"""Save a picture grid showing every flaw and some simulated camera settings.

    python -m baselines.preview
    python -m baselines.preview --images a.jpg b.jpg      # any photos

Writes <data root>/runs/baselines/augment_preview.png (--out). Each row is one image: the clean
original, the six flaws, then four simulated camera settings.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from camawaremoe.utils.paths import resolve_data_path

from .augment import FLAWS, apply_flaw, simulate_camera
from .common import runs_dir

CAMERA_EXAMPLES = [  # (label, settings)
    ("dim: ISO200 1/1250 f20", {"iso": 200, "shutter": 1 / 1250, "aperture": 20}),
    ("normal: ISO800 1/160 f8", {"iso": 800, "shutter": 1 / 160, "aperture": 8}),
    ("grainy: ISO12800 1/1250 f13", {"iso": 12800, "shutter": 1 / 1250, "aperture": 13}),
    ("slow: ISO200 0.4s f20", {"iso": 200, "shutter": 0.4, "aperture": 20}),
]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiny-root", default="tiny_imagenet", help="relative to the data root")
    p.add_argument("--images", nargs="*", help="use these image files instead")
    p.add_argument("--n", type=int, default=4, help="number of rows (images)")
    p.add_argument("--size", type=int, default=128, help="tile size in pixels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="default: <data root>/runs/baselines/augment_preview.png")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else runs_dir() / "augment_preview.png"

    rng = np.random.default_rng(args.seed)
    if args.images:
        paths = [Path(x) for x in args.images][: args.n]
    else:
        files = sorted((resolve_data_path(args.tiny_root) / "train").glob("*/images/*.JPEG"))
        if not files:
            sys.exit(f"No images found under {args.tiny_root}/train. Pass --tiny-root or --images.")
        paths = [files[i] for i in rng.choice(len(files), args.n, replace=False)]

    labels = ["clean"] + FLAWS + [c[0] for c in CAMERA_EXAMPLES]
    S, pad, head = args.size, 4, 34
    grid = Image.new("RGB", (len(labels) * (S + pad) + pad, head + len(paths) * (S + pad) + pad), "white")
    draw = ImageDraw.Draw(grid)
    for j, lab in enumerate(labels):
        x = pad + j * (S + pad)
        for k, part in enumerate(lab.split(": ")):
            draw.text((x + 2, 2 + 14 * k), part, fill=(40, 40, 40))

    for i, path in enumerate(paths):
        img = Image.open(path).convert("RGB")
        tiles = [img] + [apply_flaw(img, f, rng, severity=0.6) for f in FLAWS]
        tiles += [simulate_camera(img, s, rng)[0] for _, s in CAMERA_EXAMPLES]
        for j, t in enumerate(tiles):
            grid.paste(t.resize((S, S), Image.BICUBIC), (pad + j * (S + pad), head + pad + i * (S + pad)))

    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
