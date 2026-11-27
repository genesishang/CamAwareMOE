"""Image transforms for a model, from its config (configs/model/*.yaml):

    input_size: 224    # what the model sees
    resize: 256        # eval: resize the short side to this, then center-crop input_size
    normalize: imagenet
"""

NORMALIZE = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}


def build_transform(model_cfg, train):
    from torchvision import transforms as T

    size = model_cfg.get("input_size", 224)
    mean, std = NORMALIZE[model_cfg.get("normalize", "imagenet")]
    if train:
        steps = [T.RandomResizedCrop(size, scale=(0.35, 1.0)), T.RandomHorizontalFlip()]
    else:
        steps = [T.Resize(model_cfg.get("resize", round(size * 256 / 224))), T.CenterCrop(size)]
    return T.Compose([*steps, T.ToTensor(), T.Normalize(mean, std)])
