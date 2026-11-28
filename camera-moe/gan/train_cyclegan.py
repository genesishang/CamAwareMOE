"""Generator 2: learn clean Tiny-ImageNet image -> VizWiz-style photo, from unpaired images.

    python -m gan.train_cyclegan --res 128 --batch 8 --steps 40000

CycleGAN: two generators (clean->VizWiz, VizWiz->clean) and two discriminators. The cycle
loss (clean -> VizWiz -> clean should return the original) keeps the object intact, so the
class label stays valid. The VizWiz side uses vizwiz_pool.csv, which already excludes the
VizWiz-Classification test photos.

Sample grids (rows: clean | clean->VizWiz | real VizWiz | VizWiz->clean) go to --out.
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

import config as C
from gan.amp import Precision, step
from gan.models import ImageDiscriminator, ResnetGenerator
from gan.vizwiz_data import ImageSet


class Pool:
    """History of generated images for the discriminator (stabilizes CycleGAN training)."""

    def __init__(self, size=50):
        self.size, self.items = size, []

    def __call__(self, x):
        out = []
        for img in x.detach():
            if len(self.items) < self.size:
                self.items.append(img)
                out.append(img)
            elif random.random() < 0.5:
                i = random.randrange(self.size)
                out.append(self.items[i])
                self.items[i] = img
            else:
                out.append(img)
        return torch.stack(out)


def forever(dl):
    while True:
        yield from dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny-index", default=str(C.TINY_INDEX))
    ap.add_argument("--vizwiz-index", default=str(C.VIZWIZ_POOL_INDEX))
    ap.add_argument("--out", default="runs/cyclegan")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--cycle", type=float, default=10.0, help="cycle-consistency weight")
    ap.add_argument("--identity", type=float, default=5.0,
                    help="identity weight (keeps colors from drifting when unnecessary); 0 to disable")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    dev = torch.device(args.device)
    prec = Precision(dev)
    print(f"device: {prec.describe()}")

    A = ImageSet(args.tiny_index, "train", args.res, stretch=True)     # clean
    B = ImageSet(args.vizwiz_index, "train", args.res)                 # VizWiz
    print(f"clean images: {len(A)}   VizWiz images: {len(B)}")
    mk = lambda ds: DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers // 2,
                               drop_last=True, pin_memory=dev.type == "cuda",
                               persistent_workers=args.workers > 1)
    itA, itB = forever(mk(A)), forever(mk(B))
    fA = torch.stack([A[i] for i in range(0, len(A), max(1, len(A) // 6))][:6]).to(dev)
    fB = torch.stack([B[i] for i in range(0, len(B), max(1, len(B) // 6))][:6]).to(dev)

    G_AB, G_BA = ResnetGenerator().to(dev), ResnetGenerator().to(dev)
    D_A, D_B = ImageDiscriminator().to(dev), ImageDiscriminator().to(dev)
    optG = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()), args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()), args.lr, betas=(0.5, 0.999))
    # Constant learning rate for the first half, then linear decay to 0 (standard CycleGAN schedule).
    decay = lambda s: 1.0 if s < args.steps // 2 else max(0.0, 2 * (1 - s / args.steps))
    schG = torch.optim.lr_scheduler.LambdaLR(optG, decay)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, decay)
    scG, scD = prec.scaler(), prec.scaler()
    poolA, poolB = Pool(), Pool()
    mse = lambda p, t: F.mse_loss(p.float(), torch.full_like(p.float(), t))  # least-squares GAN

    def save(name):
        torch.save({"G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(), "D_A": D_A.state_dict(),
                    "D_B": D_B.state_dict(), "args": vars(args)}, out / name)

    t0 = time.time()
    for s in range(1, args.steps + 1):
        a, b = next(itA).to(dev), next(itB).to(dev)
        with prec.autocast():
            fake_b, fake_a = G_AB(a), G_BA(b)
            loss_adv = mse(D_B(fake_b), 1) + mse(D_A(fake_a), 1)
            loss_cyc = F.l1_loss(G_BA(fake_b).float(), a.float()) + F.l1_loss(G_AB(fake_a).float(), b.float())
            loss_g = loss_adv + args.cycle * loss_cyc
            if args.identity:
                loss_g = loss_g + args.identity * (F.l1_loss(G_AB(b).float(), b.float()) +
                                                   F.l1_loss(G_BA(a).float(), a.float()))
        step(scG, loss_g, optG)
        with prec.autocast():
            loss_d = 0.5 * (mse(D_B(b), 1) + mse(D_B(poolB(fake_b)), 0) +
                            mse(D_A(a), 1) + mse(D_A(poolA(fake_a)), 0))
        step(scD, loss_d, optD)
        schG.step()
        schD.step()

        if s % 50 == 0:
            print(f"step {s} | G adv {loss_adv.item():.3f} cyc {loss_cyc.item():.3f} | "
                  f"D {loss_d.item():.3f} | {time.time() - t0:.0f}s", flush=True)
        if s % args.sample_every == 0 or s == 1:
            G_AB.eval(); G_BA.eval()
            with torch.no_grad(), prec.autocast():
                rows = [fA, G_AB(fA).float(), fB, G_BA(fB).float()]
            save_image(torch.cat(rows) * 0.5 + 0.5, out / f"sample_{s:06d}.png", nrow=len(fA))
            G_AB.train(); G_BA.train()
        if s % args.save_every == 0:
            save("last.pt")
    save("last.pt")
    print(f"done: {args.steps} steps, checkpoint at {out / 'last.pt'}")


if __name__ == "__main__":
    main()
