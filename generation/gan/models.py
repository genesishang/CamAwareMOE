"""Settings-conditioned image-to-image GAN (pix2pix-style).

Generator: clean image + camera settings (+ random noise) -> what that camera would have
captured. ImageNet-ES gives paired training data: every scene's clean reference image and
its photos under 64 known manual settings. Because we choose the settings at generation
time, every synthetic image comes with its settings attached, which is what the metadata
router needs.

Discriminator: PatchGAN that sees (clean image, captured image, settings) and judges, patch
by patch, whether the capture is real or generated for those settings.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class FiLM(nn.Module):
    """Scale and shift feature channels from the conditioning vector. Starts as identity."""

    def __init__(self, cond_dim, ch):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 2 * ch)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, c):
        g, b = self.lin(c).chunk(2, dim=1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]


class Down(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 4, 2, 1)
        self.norm = nn.InstanceNorm2d(cout, affine=False)
        self.film = FiLM(cond_dim, cout)

    def forward(self, x, c):
        return F.leaky_relu(self.film(self.norm(self.conv(x)), c), 0.2)


class Up(nn.Module):
    # Nearest upsample + 3x3 conv instead of transposed conv, to avoid checkerboard artifacts
    # that a noise-sensitive discriminator would latch onto.
    def __init__(self, cin, cskip, cout, cond_dim, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv2d(cin + cskip, cout, 3, 1, 1)
        self.norm = nn.InstanceNorm2d(cout, affine=False)
        self.film = FiLM(cond_dim, cout)
        self.drop = nn.Dropout2d(dropout) if dropout else nn.Identity()

    def forward(self, x, skip, c):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = self.conv(torch.cat([x, skip], dim=1))
        return self.drop(F.relu(self.film(self.norm(x), c)))


class Generator(nn.Module):
    def __init__(self, meta_dim=5, z_dim=32, base=64, n_down=4, cond_dim=128):
        super().__init__()
        self.z_dim = z_dim
        # Settings + a random vector z -> conditioning code. z lets the same settings give
        # slightly different captures, like ImageNet-ES's repeated shots.
        self.cond = nn.Sequential(nn.Linear(meta_dim + z_dim, cond_dim), nn.SiLU(),
                                  nn.Linear(cond_dim, cond_dim), nn.SiLU())
        chs = [min(base * 2 ** i, base * 8) for i in range(n_down + 1)]
        # Input: RGB + one channel of per-pixel noise (raw material for sensor noise).
        self.inp = nn.Conv2d(4, chs[0], 3, 1, 1)
        self.downs = nn.ModuleList(Down(chs[i], chs[i + 1], cond_dim) for i in range(n_down))
        self.ups = nn.ModuleList(
            Up(chs[i + 1], chs[i], chs[i], cond_dim, dropout=0.2 if i >= n_down - 2 else 0.0)
            for i in reversed(range(n_down)))
        self.out = nn.Conv2d(chs[0], 3, 3, 1, 1)

    def forward(self, clean, meta, z=None):
        b, _, h, w = clean.shape
        if z is None:
            z = torch.randn(b, self.z_dim, device=clean.device, dtype=clean.dtype)
        c = self.cond(torch.cat([meta, z], dim=1))
        x = F.leaky_relu(self.inp(torch.cat([clean, torch.randn_like(clean[:, :1])], 1)), 0.2)
        skips = [x]
        for d in self.downs:
            x = d(x, c)
            skips.append(x)
        skips.pop()  # the bottleneck itself
        for u in self.ups:
            x = u(x, skips.pop(), c)
        return torch.tanh(self.out(x))


class PatchDiscriminator(nn.Module):
    def __init__(self, meta_dim=5, base=64):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3 + 3 + meta_dim, base, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base, base * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 2, base * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 4, base * 8, 4, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 8, 1, 4, 1, 1)),
        )

    def forward(self, clean, img, meta):
        m = meta[:, :, None, None].expand(-1, -1, *img.shape[-2:])
        return self.net(torch.cat([clean, img, m], dim=1))


# ---------------------------------------------------------------------------------------
# Generator 2 (VizWiz-style): unpaired CycleGAN components. No settings: VizWiz photos have
# no clean originals and no recorded settings, so the translation is learned from two
# unpaired image sets.

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch))

    def forward(self, x):
        return x + self.body(x)


class ResnetGenerator(nn.Module):
    """CycleGAN generator: downsample twice, residual blocks, upsample twice."""

    def __init__(self, base=64, n_blocks=6):
        super().__init__()
        def conv(cin, cout, k, s=1, p=0):
            return [nn.Conv2d(cin, cout, k, s, p), nn.InstanceNorm2d(cout), nn.ReLU(True)]
        layers = [nn.ReflectionPad2d(3), *conv(3, base, 7),
                  *conv(base, base * 2, 3, 2, 1), *conv(base * 2, base * 4, 3, 2, 1)]
        layers += [ResBlock(base * 4) for _ in range(n_blocks)]
        for cin, cout in [(base * 4, base * 2), (base * 2, base)]:
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), *conv(cin, cout, 3, 1, 1)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(base, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ImageDiscriminator(nn.Module):
    """PatchGAN on a single image (no condition)."""

    def __init__(self, base=64):
        super().__init__()
        def block(cin, cout, s, norm=True):
            return [nn.Conv2d(cin, cout, 4, s, 1)] + ([nn.InstanceNorm2d(cout)] if norm else []) + \
                   [nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*block(3, base, 2, norm=False), *block(base, base * 2, 2),
                                 *block(base * 2, base * 4, 2), *block(base * 4, base * 8, 1),
                                 nn.Conv2d(base * 8, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)
