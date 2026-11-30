"""diff_vizwiz: the diffusion version of GAN 2 (VizWiz look), as a LoRA on Stable Diffusion 1.5.

Training (python -m generation.gan.train --config configs/generate/diff_vizwiz.yaml): a LoRA on the U-Net's
attention layers learns what VizWiz photos look like from the VizWiz pool's train photos (generation.gan.index:
every VizWiz-Classification test photo removed by name and by dHash), all with one caption,
train.caption ("a vizwiz-style photo"). No labels are needed. The VAE and text encoder stay frozen.
Writes model/last.pt (the LoRA weights and its settings) and sample grids (rows: Tiny photo | img2img at
generate.strength) every train.sample_every steps.

Generation (generation.gan.generate): each Tiny photo is upscaled to generate.sd_res, encoded, noised to
generate.strength and denoised (DDIM, generate.steps, classifier-free guidance generate.guidance) with the
prompt generate.prompt ("a vizwiz-style photo of a {name}"), then shrunk to generate.res, near GAN 2's size so
resolution doesn't become the difference. The label is the Tiny photo's. Pick the strength first with
python -m generation.diffusion.sweep: too low gives a blurry upscale with no VizWiz look, too high redraws the
object and breaks the label.

model.base names the Stable Diffusion weights on Hugging Face (downloaded on first use).
"""

import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from generation.gan.amp import step
from generation.gan.common import checkpoint, model_dir, read_index
from generation.gan.data import ImageSet, load_clean

LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]


@dataclass
class StableDiffusion:
    tokenizer: object
    text_encoder: torch.nn.Module
    vae: torch.nn.Module
    unet: torch.nn.Module
    scheduler_config: dict

    def to(self, dev):
        for m in (self.text_encoder, self.vae, self.unet):
            m.to(dev)
        return self

    @property
    def vae_scale(self):
        return 2 ** (len(self.vae.config.block_out_channels) - 1)

    @property
    def latent_factor(self):
        return self.vae.config.scaling_factor


def load_components(cfg):
    """Tokenizer, text encoder, VAE, U-Net and scheduler settings of model.base, all frozen, on the CPU."""
    base = cfg["model"]["base"]
    if base == "tiny-random":  # tests only: a few-thousand-parameter stand-in, no download
        sd = _tiny_random()
    else:
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        rev = cfg["model"].get("revision")
        sd = StableDiffusion(CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", revision=rev),
                             CLIPTextModel.from_pretrained(base, subfolder="text_encoder", revision=rev),
                             AutoencoderKL.from_pretrained(base, subfolder="vae", revision=rev),
                             UNet2DConditionModel.from_pretrained(base, subfolder="unet", revision=rev),
                             dict(DDPMScheduler.load_config(base, subfolder="scheduler", revision=rev)))
    for m in (sd.text_encoder, sd.vae, sd.unet):
        m.requires_grad_(False)
        m.eval()
    return sd


def add_lora(unet, rank):
    from peft import LoraConfig

    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    return [p for p in unet.parameters() if p.requires_grad]


def lora_state(unet):
    from peft.utils import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()}


@torch.no_grad()
def encode_prompts(sd, prompts, dev):
    tok = sd.tokenizer(prompts, padding="max_length", max_length=sd.tokenizer.model_max_length, truncation=True,
                       return_tensors="pt")
    return sd.text_encoder(tok.input_ids.to(dev))[0]


class Img2Img(torch.nn.Module):
    """G(clean, prompts) -> VizWiz-style images: clean [-1, 1] images in, the same at `res` out."""

    def __init__(self, sd, gcfg, res):
        super().__init__()
        from diffusers import DDIMScheduler

        self.sd, self.res = sd, res
        self.sched = DDIMScheduler.from_config(sd.scheduler_config)
        self.steps, self.strength = gcfg["steps"], gcfg["strength"]
        self.guidance, self.sd_res = gcfg["guidance"], gcfg["sd_res"]

    @torch.no_grad()
    def forward(self, clean, prompts, strength=None):
        sd, dev = self.sd, clean.device
        strength = self.strength if strength is None else strength
        x = F.interpolate(clean.float(), size=(self.sd_res, self.sd_res), mode="bicubic", align_corners=False)
        lat = sd.vae.encode(x.clamp(-1, 1)).latent_dist.mean * sd.latent_factor
        self.sched.set_timesteps(self.steps, device=dev)
        n = min(int(round(self.steps * strength)), self.steps)
        timesteps = self.sched.timesteps[self.steps - n:]
        if n > 0:
            lat = self.sched.add_noise(lat, torch.randn_like(lat), timesteps[:1].repeat(len(lat)))
            cond = encode_prompts(sd, list(prompts), dev)
            guided = self.guidance > 1
            emb = torch.cat([encode_prompts(sd, [""], dev).expand(len(lat), -1, -1), cond]) if guided else cond
            for t in timesteps:
                inp = torch.cat([lat, lat]) if guided else lat
                eps = sd.unet(inp, t, encoder_hidden_states=emb).sample.float()
                if guided:
                    uncond, text = eps.chunk(2)
                    eps = uncond + self.guidance * (text - uncond)
                lat = self.sched.step(eps, t, lat.float()).prev_sample
        img = sd.vae.decode(lat / sd.latent_factor).sample.float()
        return F.interpolate(img, size=(self.res, self.res), mode="area").clamp(-1, 1)


def load_img2img(cfg, dev, path=None):
    """(Img2Img with the run's LoRA, output res), the generator generation.gan.generate uses."""
    from peft.utils import set_peft_model_state_dict

    ck = torch.load(path or checkpoint(cfg), map_location="cpu")
    sd = load_components(cfg)
    add_lora(sd.unet, ck["rank"])
    set_peft_model_state_dict(sd.unet, ck["lora"])
    sd.unet.requires_grad_(False)
    G = Img2Img(sd.to(dev), cfg["generate"], cfg["generate"]["res"])
    return G.eval(), cfg["generate"]["res"]


def sample_sources(cfg, n):
    """n Tiny train photos spread over the classes, with a class name each: [(path, name)]."""
    from generation.gan.generate import tiny_names

    rows = [r for r in read_index(cfg, "tiny") if r["role"] == "train"]
    names = tiny_names(cfg)
    by_class = {}
    for r in rows:
        by_class.setdefault(r["wnid"], []).append(r)
    picks = [items[0] for _, items in sorted(by_class.items())]
    picks = picks[::max(1, len(picks) // n)][:n]
    return [(r["path"], names.get(r["wnid"], r["wnid"])) for r in picks]


def train(cfg, dev, prec, out, max_steps, workers):
    t = cfg["train"]
    steps = min(t["steps"], max_steps) if max_steps else t["steps"]
    ds = ImageSet(read_index(cfg, "vizwiz_pool"), "train", t["res"])
    print(f"VizWiz training photos: {len(ds)}")
    if not len(ds):
        sys.exit("No VizWiz training photos in the index.")
    dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=workers,
                    drop_last=len(ds) >= t["batch_size"], pin_memory=dev.type == "cuda",
                    persistent_workers=workers > 0)

    from diffusers import DDPMScheduler

    sd = load_components(cfg).to(dev)
    params = add_lora(sd.unet, t["rank"])
    for p in params:
        p.data = p.data.float()
    if t.get("gradient_checkpointing"):
        sd.unet.enable_gradient_checkpointing()
    sd.unet.train()
    print(f"LoRA rank {t['rank']}: {sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters "
          f"({prec.describe()})")
    noise_sched = DDPMScheduler.from_config(sd.scheduler_config)
    text = encode_prompts(sd, [t["caption"]], dev)
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=1e-2)
    scaler = prec.scaler()
    shows = sample_sources(cfg, 6)
    show_clean = torch.stack([load_clean(p, cfg["generate"]["res"]) for p, _ in shows]).to(dev)
    show_prompts = [cfg["generate"]["prompt"].format(name=name) for _, name in shows]

    def save():
        torch.save({"lora": lora_state(sd.unet), "rank": t["rank"], "train": t, "model": cfg["model"]},
                   checkpoint(cfg))

    def samples(n):
        sd.unet.eval()
        G = Img2Img(sd, cfg["generate"], cfg["generate"]["res"])
        with prec.autocast():
            fake = G(show_clean, show_prompts)
        save_image(torch.cat([show_clean, fake]) * 0.5 + 0.5, out / f"sample_{n:06d}.png", nrow=len(show_clean))
        sd.unet.train()

    n_step, t0, it = 0, time.time(), iter(())
    while n_step < steps:
        try:
            x = next(it)
        except StopIteration:
            it = iter(dl)
            continue
        x = x.to(dev, non_blocking=True)
        with torch.no_grad(), prec.autocast():
            lat = sd.vae.encode(x).latent_dist.sample() * sd.latent_factor
        lat = lat.float()
        noise = torch.randn_like(lat)
        ts = torch.randint(0, noise_sched.config.num_train_timesteps, (len(lat),), device=dev)
        noisy = noise_sched.add_noise(lat, noise, ts)
        target = noise if noise_sched.config.prediction_type == "epsilon" else noise_sched.get_velocity(lat, noise, ts)
        with prec.autocast():
            pred = sd.unet(noisy, ts, encoder_hidden_states=text.expand(len(lat), -1, -1)).sample
        loss = F.mse_loss(pred.float(), target)
        opt.zero_grad(set_to_none=True)
        step(scaler, loss, opt)
        n_step += 1
        if n_step % 50 == 0 or n_step == 1:
            print(f"step {n_step}/{steps}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if n_step % t["sample_every"] == 0:
            samples(n_step)
        if n_step % t["save_every"] == 0:
            save()
    save()
    samples(n_step)
    print(f"Saved {checkpoint(cfg)} (LoRA after {n_step} steps); sample grids in {model_dir(cfg)}")
    return n_step


# --------------------------------------------------------------------------------------------------
# Tests only: tiny random components, so the whole path runs on a CPU without downloading anything.
class _HashTokenizer:
    model_max_length = 16

    def __call__(self, texts, padding=None, max_length=16, truncation=True, return_tensors="pt"):
        ids = [[1] + [3 + sum(map(ord, w)) % 990 for w in s.lower().split()][: max_length - 2] + [2] for s in texts]
        ids = [x + [0] * (max_length - len(x)) for x in ids]

        class Out:
            input_ids = torch.tensor(ids)
        return Out()


def _tiny_random():
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(32, 64), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32,
                                attention_head_dim=4)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 2,
                        up_block_types=["UpDecoderBlock2D"] * 2, block_out_channels=[32, 32], latent_channels=4)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=1000, hidden_size=32, intermediate_size=37, num_attention_heads=4,
                                        num_hidden_layers=2, max_position_embeddings=16, bos_token_id=1,
                                        eos_token_id=2, pad_token_id=0))
    return StableDiffusion(_HashTokenizer(), text, vae, unet, dict(DDPMScheduler(num_train_timesteps=100).config))
