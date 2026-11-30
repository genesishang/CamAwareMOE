"""Datasets for the ImageNet-ES GAN: (clean reference, real capture, condition) triples.

The condition tells the generator how the photo was taken:
  manual photo -> the 5 encoded settings (meta.encode) + auto flag 0
  auto-exposure -> zeros except the light code + auto flag 1
Auto-exposure photos have no recorded settings, but they do have a clean reference and a
known light condition, so the GAN can also learn what the camera's own choices look like.
"""
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

import meta as M

COND_DIM = M.META_DIM + 1  # settings + auto-exposure flag


def gan_cond(iso, shutter, aperture, light, auto):
    if auto:
        v = np.zeros(M.META_DIM, np.float32)
        v[4] = M.light_code(light)
        return np.append(v, np.float32(1.0))
    return np.append(M.encode(iso, shutter, aperture, light), np.float32(0.0))


def load_rgb(path, res, crop=True):
    """Load an image as a [-1, 1] tensor of size res x res.

    Captures and VizWiz photos are resized on their short side then center-cropped; the
    64x64 references are simply resized.
    """
    img = Image.open(path).convert("RGB")
    if crop:
        img = TF.center_crop(TF.resize(img, res, antialias=True), res)
    else:
        img = TF.resize(img, [res, res], antialias=True)
    return TF.to_tensor(img) * 2 - 1


class PairedCaptures(Dataset):
    """ImageNet-ES photos paired with their scene's clean reference image."""

    def __init__(self, index_csv, role, res=128, flip=True, include_auto=True):
        if role == "test":
            raise ValueError("Never train or tune the GAN on test scenes.")
        df = pd.read_csv(index_csv)
        keep = (df.role == role) & df.ref_path.notna() & (df.ref_path != "")
        keep &= df.capture.isin(["manual", "auto"] if include_auto else ["manual"])
        self.df = df[keep].reset_index(drop=True)
        self.res, self.flip = res, flip

    def __len__(self):
        return len(self.df)

    def sample_weights(self, auto_weight):
        """Per-photo weights so auto-exposure photos (8% of pairs) are seen more often."""
        return np.where(self.df.capture == "auto", auto_weight, 1.0)

    def __getitem__(self, i):
        r = self.df.iloc[i]
         # Center-crop like the capture (aligned pairs), then pass through 64x64 so training
        # inputs match the Tiny-ImageNet images the generator transforms at generation time.
        clean = load_rgb(r.ref_path, 64)
        clean = torch.nn.functional.interpolate(clean[None], size=self.res, mode="bilinear",
                                                align_corners=False)[0]
        real = load_rgb(r.path, self.res)
        if self.flip and torch.rand(()) < 0.5:  # same flip for both, keeps them aligned
            clean, real = clean.flip(-1), real.flip(-1)
        c = gan_cond(r.iso, r.shutter, r.aperture, r.light, r.capture == "auto")
        return clean, real, torch.from_numpy(c)
