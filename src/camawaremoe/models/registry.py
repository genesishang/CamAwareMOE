"""build_model(cfg): build the model a config (configs/model/*.yaml) describes.

Any torchvision model works by name, with its ImageNet head swapped for our 200 classes. A model
torchvision doesn't have registers a builder:

    @register("my_model")
    def build(cfg):
        ...
        model.head_name = "fc"   # optional: the head's attribute name, so it trains at the full lr
        return model             # outputs logits over our 200 classes
"""

import torchvision

from .heads import swap_head

BUILDERS = {}


def register(name):
    def add(builder):
        BUILDERS[name] = builder
        return builder
    return add


def build_model(cfg):
    name = cfg["name"]
    if name in BUILDERS:
        return BUILDERS[name](cfg)
    model = torchvision.models.get_model(name, weights=cfg.get("pretrained"))
    model.head_name = swap_head(model, cfg.get("head", "imagenet_rows"))
    return model
