"""Torch datasets over the index lists (generation.gan.index): paired ImageNet-ES photos for gan_es,
plain image sets for the CycleGAN. Images are [-1, 1] tensors."""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from .settings import condition

CLEAN_RES = 64  # Tiny ImageNet's size: what the generator turns into photos at generation time


def load_rgb(path, res, crop=True):
    """An image as a [-1, 1] tensor of res x res: resized on its short side, then centre-cropped;
    crop=False stretches it to the square instead."""
    img = Image.open(path).convert("RGB")
    if crop:
        img = TF.center_crop(TF.resize(img, res, antialias=True), res)
    else:
        img = TF.resize(img, [res, res], antialias=True)
    return TF.to_tensor(img) * 2 - 1


def load_clean(path, res):
    """A clean image the way the generator gets it: centre-cropped to a square, shrunk to 64x64, then upscaled
    to res. ImageNet-ES originals (sampled_tin_no_resize: larger and not square) are cropped like their camera
    photos, so a training pair lines up, and pass through 64x64 like the Tiny ImageNet images the generator
    transforms at generation time, so training and generation inputs look the same."""
    x = load_rgb(path, CLEAN_RES)
    return F.interpolate(x[None], size=(res, res), mode="bilinear", align_corners=False)[0]


class PairedCaptures(Dataset):
    """ImageNet-ES photos with their source photo's clean original: (clean, real, condition)."""

    def __init__(self, rows, role, res=128, flip=True, include_auto=True):
        modes = ("param_control", "auto_exposure") if include_auto else ("param_control",)
        self.rows = [r for r in rows if r["role"] == role and r["mode"] in modes]
        self.res, self.flip = res, flip

    def __len__(self):
        return len(self.rows)

    def sample_weights(self, auto_weight):
        """Per-photo weights, so auto_exposure photos (8% of pairs) are seen more often."""
        return np.array([auto_weight if r["mode"] == "auto_exposure" else 1.0 for r in self.rows])

    def __getitem__(self, i):
        r = self.rows[i]
        clean = load_clean(r["ref_path"], self.res)
        real = load_rgb(r["path"], self.res)
        if self.flip and torch.rand(()) < 0.5:  # the same flip for both keeps them aligned
            clean, real = clean.flip(-1), real.flip(-1)
        return clean, real, torch.from_numpy(condition(r))


class ImageSet(Dataset):
    """Images from index rows of one role. random_crop: resize the short side to 1.12x res, then random
    crop + flip (training); otherwise resize and centre-crop. stretch: square images (Tiny ImageNet),
    just resized."""

    def __init__(self, rows, role, res, random_crop=True, stretch=False):
        self.paths = [r["path"] for r in rows if r["role"] == role]
        if stretch:
            steps = [T.Resize((res, res), antialias=True)] + ([T.RandomHorizontalFlip()] if random_crop else [])
        elif random_crop:
            steps = [T.Resize(int(res * 1.12), antialias=True), T.RandomCrop(res), T.RandomHorizontalFlip()]
        else:
            steps = [T.Resize(res, antialias=True), T.CenterCrop(res)]
        self.tf = T.Compose(steps)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF.to_tensor(self.tf(Image.open(self.paths[i]).convert("RGB"))) * 2 - 1
