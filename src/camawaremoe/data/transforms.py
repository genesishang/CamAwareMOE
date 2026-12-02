"""Image transforms for a model, from its config (configs/model/*.yaml):

    input_size: 224    # what the model sees
    resize: 256        # eval: resize the short side to this, then center-crop input_size
    normalize: imagenet

    build_transform(model, train=True)    training: random crop + flip
    build_transform(model, train=False)   evaluation: resize + centre crop

Training images get no damage here: the damage the baselines train with is in baselines/augment.py.
"""

NORMALIZE = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}
TRAIN_SCALE = (0.35, 1.0)   # random crop: share of the photo's area kept


def build_transform(model_cfg, train):
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    if not train:
        return T.Compose([*_eval_crop(model_cfg), *_finish(model_cfg)])
    return T.Compose([T.RandomResizedCrop(size, scale=TRAIN_SCALE), T.RandomHorizontalFlip(), *_finish(model_cfg)])


def _eval_crop(model_cfg):
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    return [T.Resize(model_cfg.get("resize", round(size * 256 / 224))), T.CenterCrop(size)]


def _finish(model_cfg):
    from torchvision import transforms as T

    mean, std = NORMALIZE[model_cfg.get("normalize", "imagenet")]
    return [T.ToTensor(), T.Normalize(mean, std)]
