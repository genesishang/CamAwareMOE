"""Image transforms for a model, from its config (configs/model/*.yaml):

    input_size: 224    # what the model sees
    resize: 256        # eval: resize the short side to this, then center-crop input_size
    normalize: imagenet

A training recipe (configs/train/*.yaml) can also degrade images:

    corruptions: vizwiz_v1   # configs/corrupt/: framing, occlusion, rotation (FRM, OBS, ROT)
    camera_sim: phone_v2     # configs/sim/: exposure, motion blur, noise, JPEG (DRK, BRT, BLR)

Then the transform returns (image tensor, quality labels) instead of the tensor alone, in this order:
corruptions on the full photo, crop to input_size, the camera simulator at the size the model sees,
then tensor and normalisation.

    build_transform(model, train=True, degrade=recipe)   training: random damage every time it is read;
                                                         random crop + flip, except framed images, which
                                                         are only resized (the framing already cropped)
    build_degraded_eval(model, recipe, seed)             validation / degraded test: each image's damage
                                                         fixed by (seed, its index), so it is the same in
                                                         every epoch, run seed and experiment
    build_transform(model, train=False)                  clean evaluation
"""

import math

import numpy as np
import torch

from .camera_sim import CameraSim, fresh_rng
from .corruptions import Corruptions

NORMALIZE = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}
QUALITY_FLAWS = ("BLR", "DRK", "BRT", "FRM", "OBS", "ROT")   # order of the multi-hot "flaws" label
EVAL_SEED = 0   # the fixed damage of degraded validation and test sets


def degrades(recipe):
    """Whether a training recipe degrades images."""
    return bool(recipe and (recipe.get("camera_sim") or recipe.get("corruptions")))


def build_transform(model_cfg, train, degrade=None):
    """degrade: a training recipe; its camera_sim / corruptions pieces (if any) are applied in training."""
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    if not train:
        return T.Compose([*_eval_crop(model_cfg), *_finish(model_cfg)])
    crop = [T.RandomResizedCrop(size, scale=(0.35, 1.0)), T.RandomHorizontalFlip()]
    if not degrades(degrade):
        return T.Compose([*crop, *_finish(model_cfg)])
    framed = T.Compose([T.Resize(size), T.CenterCrop(size), T.RandomHorizontalFlip()])
    return Degrade(degrade, T.Compose(crop), T.Compose(_finish(model_cfg)), framed_crop=framed)


def build_degraded_eval(model_cfg, degrade, seed=EVAL_SEED):
    """Evaluation crop with the recipe's damage, fixed per image by (seed, index)."""
    from torchvision import transforms as T

    return Degrade(degrade, T.Compose(_eval_crop(model_cfg)), T.Compose(_finish(model_cfg)), seed=seed)


def _eval_crop(model_cfg):
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    return [T.Resize(model_cfg.get("resize", round(size * 256 / 224))), T.CenterCrop(size)]


def _finish(model_cfg):
    from torchvision import transforms as T

    mean, std = NORMALIZE[model_cfg.get("normalize", "imagenet")]
    return [T.ToTensor(), T.Normalize(mean, std)]


class Degrade:
    """A transform with degradation. Returns (tensor, quality), where quality is
    {"camera": [log2 ISO, log2 shutter, ev] (NaN without a camera sim), "flaws": multi-hot over
    QUALITY_FLAWS}: the labels the MoE's router and settings head learn from.

    With a seed, the damage is fixed per image: call it as transform(image, index).
    damage=False (real camera shots, e.g. ImageNet-ES) only crops: no corruptions, no camera sim,
    and both labels NaN, since the photo's flaws aren't known (not "no flaws")."""

    takes_index = True

    def __init__(self, recipe, crop, finish, framed_crop=None, seed=None):
        corrupt_cfg, sim_cfg = recipe.get("corruptions"), recipe.get("camera_sim")
        self.corruptions = Corruptions(corrupt_cfg) if corrupt_cfg else None
        self.sim = CameraSim(sim_cfg) if sim_cfg else None
        self.crop, self.finish, self.framed_crop, self.seed = crop, finish, framed_crop, seed

    def __call__(self, image, index=None, damage=True):
        if not damage:
            unknown = {"camera": torch.full((3,), math.nan), "flaws": torch.full((len(QUALITY_FLAWS),), math.nan)}
            return self.finish(self.crop(image)), unknown
        if self.seed is None:
            rng = fresh_rng()
        else:
            if index is None:
                raise ValueError("a fixed-seed Degrade needs the image's index")
            rng = np.random.default_rng([self.seed, index])
        flaws = []
        if self.corruptions:
            image, applied = self.corruptions(image, rng)
            flaws += applied
        # A framed photo is already cropped: zooming in again could leave none of the object.
        crop = self.framed_crop if self.framed_crop and "FRM" in flaws else self.crop
        image = crop(image)
        camera = [math.nan] * 3
        if self.sim:
            image, cam = self.sim(image, rng)
            camera = cam.vector()
            flaws += self.sim.flaws(cam)
        quality = {"camera": torch.tensor(camera, dtype=torch.float32),
                   "flaws": torch.tensor([f in flaws for f in QUALITY_FLAWS], dtype=torch.float32)}
        return self.finish(image), quality
