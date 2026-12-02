"""Models: build any configured model with build_model(cfg).

    registry.py   build_model(cfg) and @register for custom builders; standard torchvision
                  models (resnet50, resnet152, mobilenet_v3_large, efficientnet_b0, ...) need no code
    heads.py      swap the 1000-class ImageNet head for our 200 classes

The MoE is not here: it's built in baselines/moe.py, in the Tiny ImageNet label space, so it compares with the
baselines trained on the same data (EXPERIMENT_CHOICES.md 13, which supersedes the plan in 1.3).

Rule: models/ never imports data/ (and vice versa); train/ and eval/ combine them.
"""

from .registry import build_model, register

__all__ = ["build_model", "register"]
