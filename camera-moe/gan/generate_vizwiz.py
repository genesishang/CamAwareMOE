"""Generator 2 output: turn clean Tiny-ImageNet images into VizWiz-style photos.

    python -m gan.generate_vizwiz --ckpt runs/cyclegan/last.pt --out data/synth_vizwiz

Writes one JPEG per image and index_<role>.csv (path, wnid, label, role, source, capture,
has_settings=False). These photos have no camera settings; in classifier training they go
in with the "missing" flag.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF

import config as C
from gan.amp import Precision
from gan.data import load_rgb
from gan.models import ResnetGenerator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=str(C.TINY_INDEX))
    ap.add_argument("--role", default="train", choices=["train", "tune"])
    ap.add_argument("--out", default="data/synth_vizwiz")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-class", type=int, default=0, help="random N clean images per class (0 = all)")
    ap.add_argument("--part", type=int, default=0, help="with --per-class: which disjoint slice (0, 1, 2, ...)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    prec = Precision(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    res = ck["args"]["res"]
    G = ResnetGenerator().to(dev).eval()
    G.load_state_dict(ck["G_AB"])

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
    rows = []
    for s in range(0, len(df), args.batch):
        chunk = df.iloc[s:s + args.batch]
        x = torch.stack([load_rgb(p, res, crop=False) for p in chunk.path]).to(dev)
        with torch.no_grad(), prec.autocast():
            y = G(x).float() * 0.5 + 0.5
        for r, img in zip(chunk.itertuples(index=False), y):
            p = out / r.wnid / f"{Path(r.path).stem}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            TF.to_pil_image(img.clamp(0, 1)).save(p, quality=95)
            rows.append(dict(path=str(p), wnid=r.wnid, label=r.label, role=args.role,
                             source="gan_vizwiz", capture="vizwiz_style", has_settings=False))
        print(f"{min(s + args.batch, len(df))}/{len(df)}", flush=True)
    pd.DataFrame(rows).to_csv(out / f"index_{args.role}.csv", index=False)
    print(f"wrote {len(rows)} images and {out / f'index_{args.role}.csv'}")


if __name__ == "__main__":
    main()
