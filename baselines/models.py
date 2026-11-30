"""Baseline models for the camera-aware MoE project.

Every model here outputs one score per class (200 Tiny-ImageNet classes).
The MoE models will be added to this file later.
"""
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 200


def build_model(name, num_classes=NUM_CLASSES, pretrained=True):
    """Return a model by name, with its last layer resized to num_classes.

    pretrained=True starts from weights trained on ImageNet-1K, which
    torchvision downloads automatically the first time.
    """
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
    for name in ["mobilenet_v3", "resnet50", "resnet152"]:
        model = build_model(name)
        model.eval()  # evaluation mode: turns off training-only behavior
        with torch.no_grad():  # no learning here, so skip gradient tracking
            scores = model(fake_images)
        print(f"{name:13s} {count_parameters(model) / 1e6:6.1f}M parameters, "
              f"output shape {tuple(scores.shape)}")