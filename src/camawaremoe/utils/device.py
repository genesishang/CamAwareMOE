"""The compute device, and mixed precision for it."""

import torch


def pick_device(preferred=None):
    """CUDA (the 5090), else Apple MPS, else CPU; or the one asked for."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device):
    """bfloat16 on the GPU (faster, half the memory); full precision elsewhere."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
