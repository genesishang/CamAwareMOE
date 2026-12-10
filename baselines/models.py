"""Baseline models for the camera-aware MoE project.

Every model here outputs one score per class (200 Tiny-ImageNet classes).
"moe" is the camera-aware mixture of experts (baselines/moe.py, EXPERIMENT_CHOICES.md 13).
"resnet50_film" is ResNet-50 reading the same camera settings through FiLM (baselines/film.py, EXPERIMENT_CHOICES.md
17): the MoE's settings without its experts.
"""
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 200


MODELS = ("mobilenet_v3", "resnet50", "resnet152", "moe", "resnet50_film")
SETTINGS_MODELS = ("moe", "resnet50_film")   # models that read camera settings (forward_full; upper-bound test)


def build_model(name, num_classes=NUM_CLASSES, pretrained=True, **moe_kwargs):
    """Return a model by name, with its last layer resized to num_classes.

    pretrained=True starts from weights trained on ImageNet-1K, which
    torchvision downloads automatically the first time. moe_kwargs (gates,
    nudge, seed, shared_head) only for "moe".
    """
    if name == "moe":
        from .moe import MoE
        return MoE(num_classes, pretrained=pretrained, **moe_kwargs)
    if name == "resnet50_film":
        from .film import FiLMResNet
        return FiLMResNet(num_classes, pretrained=pretrained, **moe_kwargs)   # seed only
    if moe_kwargs:
        raise ValueError(f"{name} takes no MoE options ({sorted(moe_kwargs)})")
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        # The last layer ("fc") maps 2048 features to 1,000 ImageNet classes.
        # Replace it with a new layer that maps to our 200 classes.
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "resnet152":
        weights = models.ResNet152_Weights.DEFAULT if pretrained else None
        model = models.resnet152(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "mobilenet_v3":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        # MobileNet's output layer is the last item in model.classifier.
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model


def count_parameters(model):
    """Total number of trainable numbers (weights) in the model."""
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Quick check: build each model, print its size, and run 2 fake images
    # through it to confirm the output has 200 scores per image.
    import torch

    fake_images = torch.randn(2, 3, 224, 224)  # 2 images, 3 colors, 224x224
    for name in MODELS:
        model = build_model(name)
        model.eval()  # evaluation mode: turns off training-only behavior
        with torch.no_grad():  # no learning here, so skip gradient tracking
            scores = model(fake_images)
        print(f"{name:13s} {count_parameters(model) / 1e6:6.1f}M parameters, "
              f"output shape {tuple(scores.shape)}")