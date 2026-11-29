"""How realistic are the GAN's captures? Compare them to real captures of held-out scenes.

    python -m gan.eval_gan --ckpt runs/gan/last.pt

Uses the 200 tuning scenes (never seen in GAN training). For each real manual photo, the
generator gets the same clean reference and the same settings, so real and fake can be
compared directly. Reports, per setting and light condition:
  - brightness (mean intensity)
  - noise (std of the high-frequency residual)
  - sharpness (variance of the Laplacian)
for real vs. generated, plus their correlation across settings, the paired L1 error, and
FID / KID if torchmetrics[image] is installed.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config as C
from gan.data import COND_DIM, PairedCaptures
from gan.models import Generator

LAPLACE = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)


def stats(x):
    """x in [0, 1], shape B x 3 x H x W -> brightness, noise, sharpness per image."""
    gray = x.mean(1, keepdim=True)
    blur = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), 3, 1)
    lap = F.conv2d(gray, LAPLACE.to(x.device))
    return (gray.mean((1, 2, 3)), (gray - blur).flatten(1).std(1), lap.flatten(1).var(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=str(C.ES_INDEX))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=dev)
    G = Generator(meta_dim=ck.get("cond_dim", COND_DIM)).to(dev).eval()
    G.load_state_dict(ck["G"])
    ds = PairedCaptures(args.index, "tune", ck["args"]["res"], flip=False,
                        include_auto=not ck["args"].get("no_auto", False))
    if args.limit:
        ds.df = ds.df.head(args.limit)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)

    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        kid = KernelInceptionDistance(subset_size=min(1000, len(ds)), normalize=True).to(dev)
    except Exception as e:  # torchmetrics[image] not installed or weights unavailable
        print(f"FID/KID skipped ({e.__class__.__name__}): pip install 'torchmetrics[image]'")
        fid = kid = None

    recs, l1_sum, n = {"real": [], "fake": []}, 0.0, 0
    for clean, real, m in dl:
        clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
        with torch.no_grad():
            fake = G(clean, m)
        r01, f01 = real * 0.5 + 0.5, (fake * 0.5 + 0.5).clamp(0, 1)
        l1_sum += (fake - real).abs().mean((1, 2, 3)).sum().item()
        n += len(real)
        for kind, x in [("real", r01), ("fake", f01)]:
            b, s, sh = stats(x)
            recs[kind] += [dict(b=bi, s=si, sh=shi) for bi, si, shi in
                           zip(b.tolist(), s.tolist(), sh.tolist())]
        if fid is not None:
            for metric in (fid, kid):
                metric.update(r01, real=True)
                metric.update(f01, real=False)

    rows = ds.df.iloc[:n]
    setting = [f"{r.light} auto" if r.capture == "auto" else
               f"{r.light} iso{int(r.iso)} t{r.shutter:.4f} f{r.aperture}" for r in rows.itertuples()]
    real_df, fake_df = pd.DataFrame(recs["real"]), pd.DataFrame(recs["fake"])
    real_df["setting"] = fake_df["setting"] = setting  # loader is unshuffled, so rows align
    per = pd.concat({"real": real_df.groupby("setting")[["b", "s", "sh"]].mean(),
                     "fake": fake_df.groupby("setting")[["b", "s", "sh"]].mean()}, axis=1)
    out = Path(args.ckpt).parent / "eval_per_setting.csv"
    per.to_csv(out)

    print(f"\nPaired L1 (generated vs. real, [-1,1] scale): {l1_sum / n:.4f}  on {n} held-out photos")
    print("Correlation across settings between real and generated (1.0 = tracks perfectly):")
    for k, name in [("b", "brightness"), ("s", "noise"), ("sh", "sharpness")]:
        print(f"  {name:10s} {per[('real', k)].corr(per[('fake', k)]):.3f}")
    if fid is not None:
        kid_mean, kid_std = kid.compute()
        print(f"FID {fid.compute().item():.2f}   KID {kid_mean.item():.4f} ± {kid_std.item():.4f}  (lower is better)")
    print(f"Per-setting table: {out}")


if __name__ == "__main__":
    main()
