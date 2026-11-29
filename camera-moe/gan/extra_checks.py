"""Extra checks on generator 1: overfitting, a "do nothing" baseline, and per-setting values.

    python -m gan.extra_checks --ckpt runs/gan/last.pt --n 3000
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import config as C
from gan.amp import Precision
from gan.data import COND_DIM, PairedCaptures
from gan.models import Generator


def run_role(G, prec, ds, n, batch, workers, dev, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    dl = DataLoader(Subset(ds, idx), batch_size=batch, num_workers=workers)
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid_gen = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        fid_clean = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
    except Exception:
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
    k = len(idx)
    out = dict(n=k, l1_generated=l1_gen / k, l1_do_nothing=l1_clean / k)
    if fid_gen is not None:
        out["fid_generated"] = fid_gen.compute().item()
        out["fid_do_nothing"] = fid_clean.compute().item()
    return out


def per_setting_summary(csv):
    per = pd.read_csv(csv, header=[0, 1], index_col=0)
    rows = []
    for k, name in [("b", "brightness"), ("s", "noise"), ("sh", "sharpness")]:
        ratio = per[("fake", k)] / per[("real", k)].clip(lower=1e-6)
        rows.append(dict(measure=name, median_ratio_fake_over_real=ratio.median(),
                         settings_where_fake_lower=f"{(ratio < 1).mean():.0%}"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=str(C.ES_INDEX))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    prec = Precision(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    G = Generator(meta_dim=ck.get("cond_dim", COND_DIM)).to(dev).eval()
    G.load_state_dict(ck["G"])
    res, auto = ck["args"]["res"], not ck["args"].get("no_auto", False)

    results = {}
    for role in ["train", "tune"]:
        ds = PairedCaptures(args.index, role, res, flip=False, include_auto=auto)
        results[role] = run_role(G, prec, ds, min(args.n, len(ds)), args.batch, args.workers, dev, C.SEED)
    pd.set_option("display.float_format", "{:.4f}".format)
    print("\nGenerated vs. real, and clean original vs. real ('do nothing'), per role:")
    print(pd.DataFrame(results).T.to_string())
    gap = results["tune"]["l1_generated"] / max(results["train"]["l1_generated"], 1e-9)
    print(f"\nTune/train L1 ratio: {gap:.2f}  (about 1.0-1.2 = generalizes; well above = memorizing)")
    print(f"GAN vs. do-nothing L1 on tune: {results['tune']['l1_generated']:.4f} vs {results['tune']['l1_do_nothing']:.4f}")
    csv = Path(args.ckpt).parent / "eval_per_setting.csv"
    if csv.exists():
        print("\nPer-setting values (median over settings; 1.00 = generated matches real):")
        print(per_setting_summary(csv).to_string(index=False))
        print("Ratio below 1 for noise/sharpness = generated photos are smoother than real ones.")


if __name__ == "__main__":
    main()
