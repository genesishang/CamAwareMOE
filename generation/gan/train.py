"""Step 2: train the generator. Writes <output_dir>/model/: last.pt, sample grids, train_config.json.

    python -m generation.gan.train --config configs/generate/gan_es_v2.yaml
    python -m generation.gan.train --config configs/generate/cyclegan_vizwiz.yaml

gan_es (generator 1): clean original + condition -> camera photo, learned from ImageNet-ES es-val
    train scenes: param_control photos (condition: settings) and auto_exposure photos (condition:
    "auto" + light). Hinge GAN loss + L1 to the real photo of the same scene and settings.
    Sample grids: rows clean | real | generated, on fixed tune scenes. With train.snapshot_every: N, a
    generator-only snapshot model/G_epochNN.pt every N epochs, to pick the best epoch (evaluate and
    extra_checks take --checkpoint G_epochNN.pt; so does generate).
cyclegan (generator 2): clean Tiny ImageNet <-> VizWiz, from unpaired images. Least-squares GAN loss,
    cycle loss (clean -> VizWiz -> clean returns the original, so the object and its label survive)
    and identity loss. Sample grids: rows clean | clean->VizWiz | real VizWiz | VizWiz->clean.
diff_es, diff_vizwiz: the diffusion versions (generation.diffusion.camera, generation.diffusion.vizwiz).

An existing checkpoint is never overwritten silently: retraining needs --force (and then the run's
images must be regenerated with generate --force). model/train_done.json marks a finished training;
a checkpoint without it is from a stopped one (there is no resume: retrain with --force).
"""

import argparse
import itertools
import json
import random
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.utils import save_image

from camawaremoe.utils.device import pick_device

from .amp import Precision, step
from .common import (
    checkpoint,
    done_marker,
    guard_settings,
    load_gan_config,
    model_dir,
    read_index,
    snapshots,
    stale_results,
    train_settings,
)
from .data import ImageSet, PairedCaptures
from .models import Generator, ImageDiscriminator, PatchDiscriminator, ResnetGenerator
from .settings import COND_DIM


def _down(x, f):
    return F.avg_pool2d(x, f) if f > 1 else x


def train_gan_es(cfg, dev, prec, out, max_steps, workers):
    t = cfg["train"]
    pairs = read_index(cfg, "es_pairs")
    train = PairedCaptures(pairs, "train", t["res"], include_auto=t["include_auto"])
    tune = PairedCaptures(pairs, "tune", t["res"], flip=False, include_auto=t["include_auto"])
    n_auto = sum(r["mode"] == "auto_exposure" for r in train.rows)
    print(f"train pairs: {len(train)} ({n_auto} auto_exposure)   tune pairs: {len(tune)}")
    if not len(train):
        sys.exit("No training pairs in the index.")
    sampler = None
    if n_auto and t["auto_weight"] != 1:
        w = torch.as_tensor(train.sample_weights(t["auto_weight"]), dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(train), replacement=True)
    dl = DataLoader(train, batch_size=t["batch_size"], shuffle=sampler is None, sampler=sampler,
                    num_workers=workers, drop_last=len(train) >= t["batch_size"],
                    pin_memory=dev.type == "cuda", persistent_workers=workers > 0)

    # Fixed examples for the sample grids: param_control settings spread out, plus 2 auto_exposure.
    show = tune if len(tune) else train
    man = [i for i, r in enumerate(show.rows) if r["mode"] == "param_control"]
    auto = [i for i, r in enumerate(show.rows) if r["mode"] == "auto_exposure"][:2]
    n_man = min(len(man), 8 - len(auto))
    pick = [man[int(i)] for i in torch.linspace(0, len(man) - 1, n_man)] + auto if man else auto
    fc, fr, fm = (torch.stack(x).to(dev) for x in zip(*[show[i] for i in pick], strict=True))
    fz = torch.randn(len(pick), 32, device=dev)

    G = Generator(meta_dim=COND_DIM).to(dev)
    D = PatchDiscriminator(meta_dim=COND_DIM).to(dev)
    optG = torch.optim.Adam(G.parameters(), lr=t["lr"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=t["lr"], betas=(0.5, 0.999))
    scG, scD = prec.scaler(), prec.scaler()

    n_step, t0, done = 0, time.time(), False
    for epoch in range(t["epochs"]):
        for clean, real, m in dl:
            clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
            with prec.autocast():  # discriminator: hinge loss
                fake = G(clean, m)
                loss_d = F.relu(1 - D(clean, real, m)).mean() + F.relu(1 + D(clean, fake.detach(), m)).mean()
            step(scD, loss_d, optD)
            with prec.autocast():  # generator: fool D + match the real photo of the same scene and settings
                adv = -D(clean, fake, m).mean()
                l1 = F.l1_loss(_down(fake, t["l1_down"]).float(), _down(real, t["l1_down"]).float())
                loss_g = adv + t["l1_weight"] * l1
            step(scG, loss_g, optG)

            n_step += 1
            if n_step % 50 == 0:
                print(f"ep {epoch} step {n_step} | D {loss_d.item():.3f} | G adv {adv.item():.3f} "
                      f"L1 {l1.item():.4f} | {time.time() - t0:.0f}s", flush=True)
            if n_step % t["sample_every"] == 0 or n_step == 1:
                G.eval()
                with torch.no_grad(), prec.autocast():
                    ff = G(fc, fm, fz)
                save_image(torch.cat([fc, fr, ff.float()]) * 0.5 + 0.5, out / f"sample_{n_step:06d}.png",
                           nrow=len(pick))
                G.train()
            done = bool(max_steps) and n_step >= max_steps
            if done:
                break
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "train": t, "epoch": epoch, "step": n_step,
                    "cond_dim": COND_DIM}, checkpoint(cfg))
        if t.get("snapshot_every") and (epoch + 1) % t["snapshot_every"] == 0:  # generator only, for picking an epoch
            torch.save({"G": G.state_dict(), "train": t, "epoch": epoch, "step": n_step, "cond_dim": COND_DIM},
                       out / f"G_epoch{epoch + 1:02d}.pt")
        if done:
            break
    return n_step


class _Pool:
    """History of generated images for the discriminator (stabilises CycleGAN training)."""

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


def _forever(dl):
    while True:
        yield from dl


def train_cyclegan(cfg, dev, prec, out, max_steps, workers):
    t = cfg["train"]
    steps = min(t["steps"], max_steps) if max_steps else t["steps"]
    A = ImageSet(read_index(cfg, "tiny"), "train", t["res"], stretch=True)        # clean
    B = ImageSet(read_index(cfg, "vizwiz_pool"), "train", t["res"])               # VizWiz
    print(f"clean images: {len(A)}   VizWiz images: {len(B)}")
    if not len(A) or not len(B):
        sys.exit("Both image sets need training images.")

    def loader(ds):
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=workers // 2,
                          drop_last=len(ds) >= t["batch_size"], pin_memory=dev.type == "cuda",
                          persistent_workers=workers > 1)

    itA, itB = _forever(loader(A)), _forever(loader(B))
    fA = torch.stack([A[i] for i in range(0, len(A), max(1, len(A) // 6))][:6]).to(dev)
    fB = torch.stack([B[i] for i in range(0, len(B), max(1, len(B) // 6))][:6]).to(dev)

    G_AB, G_BA = ResnetGenerator().to(dev), ResnetGenerator().to(dev)
    D_A, D_B = ImageDiscriminator().to(dev), ImageDiscriminator().to(dev)
    optG = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()), t["lr"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()), t["lr"], betas=(0.5, 0.999))

    def decay(s):  # constant for the first half of the configured steps, then linear to 0
        return 1.0 if s < t["steps"] // 2 else max(0.0, 2 * (1 - s / t["steps"]))

    schG = torch.optim.lr_scheduler.LambdaLR(optG, decay)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, decay)
    scG, scD = prec.scaler(), prec.scaler()
    poolA, poolB = _Pool(), _Pool()

    def mse(p, target):  # least-squares GAN
        return F.mse_loss(p.float(), torch.full_like(p.float(), target))

    def save():
        torch.save({"G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(), "D_A": D_A.state_dict(),
                    "D_B": D_B.state_dict(), "train": t}, checkpoint(cfg))

    t0 = time.time()
    for s in range(1, steps + 1):
        a, b = next(itA).to(dev), next(itB).to(dev)
        with prec.autocast():
            fake_b, fake_a = G_AB(a), G_BA(b)
            loss_adv = mse(D_B(fake_b), 1) + mse(D_A(fake_a), 1)
            loss_cyc = F.l1_loss(G_BA(fake_b).float(), a.float()) + F.l1_loss(G_AB(fake_a).float(), b.float())
            loss_g = loss_adv + t["cycle_weight"] * loss_cyc
            if t["identity_weight"]:
                loss_g = loss_g + t["identity_weight"] * (F.l1_loss(G_AB(b).float(), b.float()) +
                                                          F.l1_loss(G_BA(a).float(), a.float()))
        step(scG, loss_g, optG)
        with prec.autocast():
            loss_d = 0.5 * (mse(D_B(b), 1) + mse(D_B(poolB(fake_b)), 0) + mse(D_A(a), 1) + mse(D_A(poolA(fake_a)), 0))
        step(scD, loss_d, optD)
        schG.step()
        schD.step()

        if s % 50 == 0:
            print(f"step {s} | G adv {loss_adv.item():.3f} cyc {loss_cyc.item():.3f} | "
                  f"D {loss_d.item():.3f} | {time.time() - t0:.0f}s", flush=True)
        if s % t["sample_every"] == 0 or s == 1:
            G_AB.eval()
            G_BA.eval()
            with torch.no_grad(), prec.autocast():
                rows = [fA, G_AB(fA).float(), fB, G_BA(fB).float()]
            save_image(torch.cat(rows) * 0.5 + 0.5, out / f"sample_{s:06d}.png", nrow=len(fA))
            G_AB.train()
            G_BA.train()
        if s % t["save_every"] == 0:
            save()
    save()
    return steps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (quick checks)")
    p.add_argument("--workers", type=int, help="data loader workers (default: the config's num_workers)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--force", action="store_true", help="retrain even though a checkpoint exists")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    out = model_dir(cfg)
    if checkpoint(cfg).exists() and not args.force:
        if not done_marker(cfg).exists():
            sys.exit(f"{checkpoint(cfg)} is from a training that was stopped before it finished. Training can't "
                     "resume: start it again with --force.")
        sys.exit(f"{checkpoint(cfg)} exists. Retrain with --force (then regenerate the images with "
                 "generate --force), or use a new output_dir in a new config.")
    done_marker(cfg).unlink(missing_ok=True)
    for old in snapshots(cfg):  # from an earlier training: they'd pass for this one's
        old.unlink()
    for old in stale_results(cfg):  # the old model's check results: the pipeline skips checks whose file exists
        old.unlink()
    # Without a checkpoint there's no model to protect (e.g. a training that failed at once): new settings may replace
    # the saved ones.
    guard_settings(out / "train_config.json", train_settings(cfg), args.force or not checkpoint(cfg).exists(),
                   "a model")
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    dev = pick_device(args.device)
    prec = Precision(dev)
    print(f"device: {prec.describe()}")
    workers = cfg["train"]["num_workers"] if args.workers is None else args.workers
    if cfg["mode"] == "diff_es":
        from generation.diffusion.camera import train as trainer
    elif cfg["mode"] == "diff_vizwiz":
        from generation.diffusion.vizwiz import train as trainer
    else:
        trainer = train_gan_es if cfg["mode"] == "gan_es" else train_cyclegan
    n = trainer(cfg, dev, prec, out, args.max_steps, workers)
    done_marker(cfg).write_text(json.dumps({"steps": n, "max_steps": args.max_steps or None}))
    print(f"done: {n} steps, checkpoint at {checkpoint(cfg)}")


if __name__ == "__main__":
    main()
