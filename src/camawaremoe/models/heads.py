"""Swap a model's 1000-class ImageNet head for one over our 200 classes.

"imagenet_rows" copies the old head's rows for our 200 classes, so before any training the model
predicts exactly what the ImageNet model predicts among them. "random" starts the head from scratch.
"""

import torch
from torch import nn

from ..classes import imagenet_indices

NUM_CLASSES = 200


def find_head(model):
    """(name, layer) of the model's last 1000-way linear layer: ('fc', ...) or ('classifier.3', ...)."""
    heads = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear) and m.out_features == 1000]
    if not heads:
        raise ValueError(f"{type(model).__name__} has no 1000-way linear head to replace")
    return heads[-1]


def swap_head(model, mode="imagenet_rows"):
    """Replace the head in place with a 200-way one. Returns the head's name."""
    name, old = find_head(model)
    new = nn.Linear(old.in_features, NUM_CLASSES)
    if mode == "imagenet_rows":
        rows = torch.tensor(imagenet_indices())
        with torch.no_grad():
            new.weight.copy_(old.weight[rows])
            new.bias.copy_(old.bias[rows])
    elif mode != "random":
        raise ValueError(f"unknown head '{mode}': use imagenet_rows or random")
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent), attr, new)
    return name
