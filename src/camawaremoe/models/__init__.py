"""Models: build any configured model with build_model(cfg).

    registry.py   build_model(cfg) and @register for custom builders; standard torchvision
                  models (resnet50, resnet152, mobilenet_v3_large, efficientnet_b0, ...) need no code
    heads.py      swap the 1000-class ImageNet head for our 200 classes

Planned:
    backbone.py   shared ResNet-50 trunk (stem..layer3)
    experts.py    expert heads (layer4 + classifier), one per quality condition
    router.py     predicts expert weights (and quality issues) from trunk features
    moe.py        trunk + router + experts, combined logits

Rule: models/ never imports data/ (and vice versa); train/ and eval/ combine them.
"""

from .registry import build_model, register

__all__ = ["build_model", "register"]
