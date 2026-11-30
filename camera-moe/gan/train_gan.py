"""Generator 1: train the ImageNet-ES-style GAN on the 800 training scenes.

    python -m gan.train_gan --res 128 --batch 64 --epochs 30

Learns clean image + condition -> camera photo, from manual photos (condition = settings)
and auto-exposure photos (condition = "auto" + light). Writes checkpoints and sample grids
(rows: clean | real | generated) to --out.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.utils import save_image

import config as C
from gan.amp import Precision, step
from gan.data import COND_DIM, PairedCaptures
from gan.models import Generator, PatchDiscriminator


def down(x, f):
    return F.avg_pool2d(x, f) if f > 1 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(C.ES_INDEX))
    ap.add_argument("--out", default="runs/gan")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (tests)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=20.0, help="weight of the paired L1 loss")
    ap.add_argument("--l1-down", type=int, default=2,
                    help="compute L1 on images average-pooled by this factor; tolerates slight misalignment")
    ap.add_argument("--no-auto", action="store_true", help="train on manual photos only")
    ap.add_argument("--auto-weight", type=float, default=4.0,
                    help="sample auto-exposure pairs this many times more often (about 25%% of batches at 4)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="also save a generator-only checkpoint every N epochs (0 = off)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    dev = torch.device(args.device)
    prec = Precision(dev)
    print(f"device: {prec.describe()}")

    train = PairedCaptures(args.index, "train", args.res, include_auto=not args.no_auto)
    tune = PairedCaptures(args.index, "tune", args.res, flip=False, include_auto=not args.no_auto)
    n_auto = (train.df.capture == "auto").sum()
    print(f"train pairs: {len(train)} ({n_auto} auto-exposure)   tune pairs: {len(tune)}")
    sampler = None
    if n_auto and args.auto_weight != 1:
        w = torch.as_tensor(train.sample_weights(args.auto_weight), dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(train), replacement=True)
    dl = DataLoader(train, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
                    num_workers=args.workers, drop_last=True, pin_memory=dev.type == "cuda",
                    persistent_workers=args.workers > 0)

    # Fixed tune examples for sample grids: 6 manual settings spread out + 2 auto-exposure.
    man_idx = tune.df.index[tune.df.capture == "manual"]
    auto_idx = tune.df.index[tune.df.capture == "auto"]
    pick = [man_idx[int(i)] for i in torch.linspace(0, len(man_idx) - 1, 6 if len(auto_idx) else 8)]
    pick += list(auto_idx[:2])
    fc, fr, fm = (torch.stack(x).to(dev) for x in zip(*[tune[i] for i in pick]))
    fz = torch.randn(len(pick), 32, device=dev)

    G = Generator(meta_dim=COND_DIM).to(dev)
    D = PatchDiscriminator(meta_dim=COND_DIM).to(dev)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scG, scD = prec.scaler(), prec.scaler()

    n_step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        for clean, real, m in dl:
            clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
            with prec.autocast():  # discriminator: hinge loss
                fake = G(clean, m)
                loss_d = F.relu(1 - D(clean, real, m)).mean() + F.relu(1 + D(clean, fake.detach(), m)).mean()
            step(scD, loss_d, optD)
            with prec.autocast():  # generator: fool D + match the real photo of the same scene and settings
                adv = -D(clean, fake, m).mean()
                l1 = F.l1_loss(down(fake, args.l1_down).float(), down(real, args.l1_down).float())
                loss_g = adv + args.l1 * l1
            step(scG, loss_g, optG)

            n_step += 1
            if n_step % 50 == 0:
                print(f"ep {epoch} step {n_step} | D {loss_d.item():.3f} | G adv {adv.item():.3f} "
                      f"L1 {l1.item():.4f} | {time.time() - t0:.0f}s", flush=True)
            if n_step % args.sample_every == 0 or n_step == 1:
                G.eval()
                with torch.no_grad(), prec.autocast():
                    ff = G(fc, fm, fz)
                save_image(torch.cat([fc, fr, ff.float()]) * 0.5 + 0.5, out / f"sample_{n_step:06d}.png",
                           nrow=len(pick))
                G.train()
            if args.max_steps and n_step >= args.max_steps:
                break
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "args": vars(args), "epoch": epoch,
                    "step": n_step, "cond_dim": COND_DIM}, out / "last.pt")
        if args.snapshot_every and (epoch + 1) % args.snapshot_every == 0:
            torch.save({"G": G.state_dict(), "args": vars(args), "epoch": epoch, "step": n_step,
                        "cond_dim": COND_DIM}, out / f"G_epoch{epoch + 1:02d}.pt")
        if args.max_steps and n_step >= args.max_steps:
            break
    print(f"done: {n_step} steps, checkpoint at {out / 'last.pt'}")


if __name__ == "__main__":
    main()
