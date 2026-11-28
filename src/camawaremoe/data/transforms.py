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
                                                         fixed by (seed, the image's path), so it is the
                                                         same in every epoch and run seed, and doesn't
                                                         move when images are added or reordered
    build_transform(model, train=False)                  clean evaluation

Labels. "flaws" is multi-hot over QUALITY_FLAWS: 1 = present, 0 = absent, NaN = unknown.
  - FRM is 1 when the framing corruption was applied, or when the training crop kept no more of the
    photo than framing does (FRM_AREA): a crop that tight is framed too, whatever made it.
  - FRM, OBS and ROT are NaN when the image's img2img source photo had that flaw (source_flaws):
    the generated image may keep it, so "absent" would be a guess.
  - Real camera photos (ImageNet-ES) are cropped only, never damaged, and all their labels are NaN.
"""

import hashlib
import math

import numpy as np
import torch

from .camera_sim import CameraSim, fresh_rng
from .corruptions import Corruptions

NORMALIZE = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}
QUALITY_FLAWS = ("BLR", "DRK", "BRT", "FRM", "OBS", "ROT")   # order of the multi-hot "flaws" label
SOURCE_LAYOUT_FLAWS = ("FRM", "OBS", "ROT")   # source photo flaws an img2img image may keep
EVAL_SEED = 0       # the fixed damage of degraded validation and test sets
TRAIN_SCALE = (0.35, 1.0)   # random crop: share of the photo's area kept
FRM_AREA = 0.6      # a crop keeping at most this share counts as framed (the framing corruption's maximum)


def degrades(recipe):
    """Whether a training recipe degrades images."""
    return bool(recipe and (recipe.get("camera_sim") or recipe.get("corruptions")))


def build_transform(model_cfg, train, degrade=None):
    """degrade: a training recipe; its camera_sim / corruptions pieces (if any) are applied in training."""
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    if not train:
        return T.Compose([*_eval_crop(model_cfg), *_finish(model_cfg)])
    if not degrades(degrade):
        return T.Compose([T.RandomResizedCrop(size, scale=TRAIN_SCALE), T.RandomHorizontalFlip(), *_finish(model_cfg)])
    return Degrade(degrade, model_cfg, train=True)


def build_degraded_eval(model_cfg, degrade, seed=EVAL_SEED):
    """Evaluation crop with the recipe's damage, fixed per image by (seed, image path)."""
    return Degrade(degrade, model_cfg, train=False, seed=seed)


def _eval_crop(model_cfg):
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    return [T.Resize(model_cfg.get("resize", round(size * 256 / 224))), T.CenterCrop(size)]


def _finish(model_cfg):
    from torchvision import transforms as T

    mean, std = NORMALIZE[model_cfg.get("normalize", "imagenet")]
    return [T.ToTensor(), T.Normalize(mean, std)]


def stable_hash(text):
    """A 64-bit number from a string, the same in every process and on every machine."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:16], 16)


class Degrade:
    """A transform with degradation. Returns (tensor, quality), where quality is
    {"camera": [log2 ISO, log2 shutter, ev] (NaN without a camera sim), "flaws": over QUALITY_FLAWS
    (see the module docstring)}: the labels the MoE's router and settings head learn from.

    Called by ImageDataset as transform(image, key=..., damage=..., source_flaws=...). With a seed,
    the damage is fixed by (seed, key); without one it is drawn afresh each time."""

    per_item = True

    def __init__(self, recipe, model_cfg, train, seed=None):
        from torchvision import transforms as T

        corrupt_cfg, sim_cfg = recipe.get("corruptions"), recipe.get("camera_sim")
        self.corruptions = Corruptions(corrupt_cfg) if corrupt_cfg else None
        self.sim = CameraSim(sim_cfg) if sim_cfg else None
        self.train, self.seed = train, seed
        self.size = model_cfg.get("input_size", 224)
        self.eval_crop = T.Compose(_eval_crop(model_cfg))
        self.framed_crop = T.Compose([T.Resize(self.size), T.CenterCrop(self.size)])
        self.finish = T.Compose(_finish(model_cfg))

    def __call__(self, image, key=None, damage=True, source_flaws=()):
        if not damage:
            image, _ = self._crop(image, framed=False)
            unknown = {"camera": torch.full((3,), math.nan), "flaws": torch.full((len(QUALITY_FLAWS),), math.nan)}
            return self.finish(image), unknown
        if self.seed is None:
            rng = fresh_rng()
        else:
            if key is None:
                raise ValueError("a fixed-seed Degrade needs the image's key (its path)")
            rng = np.random.default_rng([self.seed, stable_hash(key)])
        flaws = set()
        if self.corruptions:
            image, applied = self.corruptions(image, rng)
            flaws.update(applied)
        image, kept = self._crop(image, framed="FRM" in flaws)
        if kept <= FRM_AREA:
            flaws.add("FRM")
        camera = [math.nan] * 3
        if self.sim:
            image, cam = self.sim(image, rng)
            camera = cam.vector()
            flaws.update(self.sim.flaws(cam))
        unknown = {f for f in source_flaws if f in SOURCE_LAYOUT_FLAWS}
        labels = [math.nan if f in unknown else float(f in flaws) for f in QUALITY_FLAWS]
        quality = {"camera": torch.tensor(camera, dtype=torch.float32),
                   "flaws": torch.tensor(labels, dtype=torch.float32)}
        return self.finish(image), quality

    def _crop(self, image, framed):
        """(image at model size, share of the photo's area it kept). Evaluation: resize + centre crop.
        Training: a framed photo is only resized (it is already cropped; zooming in again could
        leave none of the object), anything else gets the random crop. Both are flipped half the time."""
        from torchvision.transforms import RandomResizedCrop
        from torchvision.transforms import functional as F

        if not self.train:
            return self.eval_crop(image), 1.0
        if framed:
            image, kept = self.framed_crop(image), 1.0
        else:
            top, left, h, w = RandomResizedCrop.get_params(image, scale=TRAIN_SCALE, ratio=(3 / 4, 4 / 3))
            kept = h * w / (image.width * image.height)
            image = F.resized_crop(image, top, left, h, w, [self.size, self.size])
        if torch.rand(1).item() < 0.5:
            image = F.hflip(image)
        return image, kept
