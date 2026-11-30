"""diff_es: the diffusion version of GAN 1 (camera settings), a conditional image-to-image diffusion model.

Training (python -m generation.gan.train --config configs/generate/diff_es.yaml) uses exactly GAN 1's data:
ImageNet-ES es-val pairs of the index's train scenes (clean original, real capture, camera), the same aligned
preprocessing (generation.gan.data: the original centre-cropped, passed through 64x64 and enlarged, like the
Tiny ImageNet photos it gets later), auto-exposure pairs drawn train.auto_weight times as often, and GAN 1's
6-number condition (generation.gan.settings: log ISO, log shutter, log aperture, exposure, light, auto flag).

Model: a pixel-space U-Net (diffusers UNet2DModel, model.channels per level) trained from scratch at
train.res. Its input is the noisy capture with the clean image concatenated (6 channels, as in SR3 /
Palette); the condition goes through a small MLP and is added to the timestep embedding, so the exact
numbers steer every block (text would handle ISO 3200 vs 12800 poorly). DDPM loss (train.prediction:
epsilon or v), an EMA copy of the weights (train.ema) is what gets saved and sampled.

Memory: a training image keeps about 0.9 GB of activations for the backward pass, so a batch of 64 doesn't fit
a 32 GB card. train.micro_batch runs each batch in pieces of that size and adds up their gradients: the same
update as the whole batch at once, with a fraction of the memory. train.gradient_checkpointing saves more
(activations are recomputed in the backward pass, ~30% slower).

Writes model/last.pt (EMA weights, after every epoch), model/G_epochNN.pt snapshots every
train.snapshot_every epochs (the same names as GAN 1's, so evaluate / extra_checks / plot_settings /
generate --checkpoint take them), and sample grids (rows: clean | real | generated) every train.sample_every
steps. Sampling is DDIM with generate.steps steps, so generation and the checks call the model like GAN 1:
G(clean, condition) -> image.
"""

import copy
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.utils import save_image

from generation.gan.amp import Precision
from generation.gan.common import checkpoint, model_dir, read_index
from generation.gan.data import PairedCaptures
from generation.gan.settings import COND_DIM


class CondUNet(nn.Module):
    """noise prediction(noisy capture, timestep, clean image, condition)."""

    def __init__(self, res, channels, layers_per_block=2, attention=None):
        super().__init__()
        from diffusers import UNet2DModel

        attention = attention or [False] * len(channels)
        self.arch = {"res": res, "channels": list(channels), "layers_per_block": layers_per_block,
                     "attention": list(attention)}
        self.unet = UNet2DModel(
            sample_size=res, in_channels=6, out_channels=3, block_out_channels=tuple(channels),
            layers_per_block=layers_per_block,
            down_block_types=tuple("AttnDownBlock2D" if a else "DownBlock2D" for a in attention),
            up_block_types=tuple("AttnUpBlock2D" if a else "UpBlock2D" for a in reversed(attention)),
            class_embed_type="identity")
        temb = channels[0] * 4
        self.cond = nn.Sequential(nn.Linear(COND_DIM, temb), nn.SiLU(), nn.Linear(temb, temb))
        nn.init.zeros_(self.cond[-1].weight)  # starts as an unconditioned model; learns to use the setting
        nn.init.zeros_(self.cond[-1].bias)

    def forward(self, noisy, t, clean, m):
        return self.unet(torch.cat([noisy, clean], 1), t, class_labels=self.cond(m.float())).sample


def build(cfg):
    m = cfg["model"]
    return CondUNet(cfg["train"]["res"], m["channels"], m.get("layers_per_block", 2), m.get("attention"))


def noise_schedule(t):
    from diffusers import DDPMScheduler

    return DDPMScheduler(num_train_timesteps=1000, beta_schedule=t.get("beta_schedule", "squaredcos_cap_v2"),
                         prediction_type=t.get("prediction", "epsilon"), clip_sample=True)


class CameraSampler(nn.Module):
    """G(clean, condition) -> capture, by DDIM in `steps` steps. Fresh noise on every call, so the same clean
    image and setting give different shots, like ImageNet-ES's repeated photos."""

    def __init__(self, net, schedule_config, steps):
        super().__init__()
        from diffusers import DDIMScheduler

        self.net, self.steps = net, steps
        self.sched = DDIMScheduler.from_config(schedule_config)

    @torch.no_grad()
    def forward(self, clean, m):
        prec = Precision(clean.device)
        clean = clean.float()
        self.sched.set_timesteps(self.steps, device=clean.device)
        x = torch.randn_like(clean)
        for t in self.sched.timesteps:
            with prec.autocast():
                pred = self.net(x, t.expand(len(x)), clean, m)
            x = self.sched.step(pred.float(), t, x).prev_sample
        return x.clamp(-1, 1)


def load_sampler(cfg, dev, path=None):
    """(CameraSampler with the checkpoint's EMA weights, res): what generation.gan.generate.load_generator returns."""
    ck = torch.load(path or checkpoint(cfg), map_location="cpu")
    net = CondUNet(**ck["arch"])
    net.load_state_dict(ck["ema"])
    G = CameraSampler(net, ck["schedule"], cfg["generate"]["steps"]).to(dev).eval()
    return G, ck["arch"]["res"]


def accumulate(net, sched, prec, scaler, clean, real, m, micro):
    """Backward pass over one batch in pieces of `micro` images: each piece's mean loss is weighted by its share of
    the batch, so the summed gradients equal one pass over the whole batch. Noise and timesteps are drawn for the
    whole batch first, as one pass would. Returns the batch's loss."""
    noise = torch.randn_like(real)
    ts = torch.randint(0, sched.config.num_train_timesteps, (len(real),), device=real.device)
    noisy = sched.add_noise(real, noise, ts)
    target = noise if sched.config.prediction_type == "epsilon" else sched.get_velocity(real, noise, ts)
    total = 0.0
    for s in range(0, len(real), micro):
        part = slice(s, s + micro)
        with prec.autocast():
            pred = net(noisy[part], ts[part], clean[part], m[part])
        loss = F.mse_loss(pred.float(), target[part]) * (len(pred) / len(real))
        scaler.scale(loss).backward()
        total += loss.item()
    return total


def train(cfg, dev, prec, out, max_steps, workers):
    t = cfg["train"]
    pairs = read_index(cfg, "es_pairs")
    data = PairedCaptures(pairs, "train", t["res"], include_auto=t["include_auto"])
    tune = PairedCaptures(pairs, "tune", t["res"], flip=False, include_auto=t["include_auto"])
    n_auto = sum(r["mode"] == "auto_exposure" for r in data.rows)
    print(f"train pairs: {len(data)} ({n_auto} auto_exposure)   tune pairs: {len(tune)}")
    if not len(data):
        sys.exit("No training pairs in the index.")
    sampler = None
    if n_auto and t["auto_weight"] != 1:
        w = torch.as_tensor(data.sample_weights(t["auto_weight"]), dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(data), replacement=True)
    dl = DataLoader(data, batch_size=t["batch_size"], shuffle=sampler is None, sampler=sampler,
                    num_workers=workers, drop_last=len(data) >= t["batch_size"],
                    pin_memory=dev.type == "cuda", persistent_workers=workers > 0)

    # Fixed examples for the sample grids, as GAN 1's: settings spread out, plus 2 auto-exposure.
    show = tune if len(tune) else data
    man = [i for i, r in enumerate(show.rows) if r["mode"] == "param_control"]
    auto = [i for i, r in enumerate(show.rows) if r["mode"] == "auto_exposure"][:2]
    n_man = min(len(man), 8 - len(auto))
    pick = [man[int(i)] for i in torch.linspace(0, len(man) - 1, n_man)] + auto if man else auto
    fc, fr, fm = (torch.stack(x).to(dev) for x in zip(*[show[i] for i in pick], strict=True))

    net = build(cfg).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    if t.get("gradient_checkpointing"):
        net.unet.enable_gradient_checkpointing()
    micro = t.get("micro_batch") or t["batch_size"]
    print(f"U-Net: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters ({prec.describe()}); "
          f"batches of {t['batch_size']} in pieces of {micro}")
    sched = noise_schedule(t)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=0.0)
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, t.get("warmup_steps", 0))))
    scaler = prec.scaler()

    def save(path):
        torch.save({"ema": ema.state_dict(), "arch": net.arch, "schedule": dict(sched.config), "train": t}, path)

    def samples(n):
        G = CameraSampler(ema, sched.config, cfg["generate"]["steps"])
        fake = G(fc, fm)
        save_image(torch.cat([fc, fr, fake]) * 0.5 + 0.5, out / f"sample_{n:06d}.png", nrow=len(fc))

    try:
        return _loop(cfg, t, dev, prec, out, max_steps, dl, net, ema, sched, opt, warm, scaler, micro, samples, save)
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"Out of GPU memory training with pieces of {micro} images. Check nvidia-smi that no other job is "
                 f"using the GPU, then lower train.micro_batch (e.g. to {max(1, micro // 2)}) and run again, or set "
                 "train.gradient_checkpointing: true (before a training has finished: it's one of the model's "
                 "settings).")


def _loop(cfg, t, dev, prec, out, max_steps, dl, net, ema, sched, opt, warm, scaler, micro, samples, save):
    n_step, t0, done = 0, time.time(), False
    for epoch in range(t["epochs"]):
        net.train()
        for clean, real, m in dl:
            clean, real, m = clean.to(dev), real.to(dev), m.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = accumulate(net, sched, prec, scaler, clean, real, m, micro)
            scaler.step(opt)
            scaler.update()
            warm.step()
            with torch.no_grad():  # EMA decay ramps up to train.ema, so early steps aren't stuck near the init
                decay = min(t["ema"], (1 + n_step) / (10 + n_step))
                for pe, pn in zip(ema.parameters(), net.parameters(), strict=True):
                    pe.lerp_(pn, 1 - decay)
                for be, bn in zip(ema.buffers(), net.buffers(), strict=True):
                    be.copy_(bn)
            n_step += 1
            if n_step % 50 == 0 or n_step == 1:
                print(f"epoch {epoch + 1} step {n_step}  loss {loss:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if n_step % t["sample_every"] == 0:
                samples(n_step)
            if max_steps and n_step >= max_steps:
                done = True
                break
        save(checkpoint(cfg))
        if t.get("snapshot_every") and (epoch + 1) % t["snapshot_every"] == 0:
            save(model_dir(cfg) / f"G_epoch{epoch + 1:02d}.pt")
        if done:
            break
    samples(n_step)
    print(f"Saved {checkpoint(cfg)} (EMA weights after {n_step} steps); sample grids in {model_dir(cfg)}")
    return n_step
