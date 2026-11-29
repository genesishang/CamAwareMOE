"""Mixed precision that works on any device.

bfloat16 needs an Ampere-or-newer NVIDIA GPU (compute capability 8+). Older cards such as
Turing's Quadro RTX 8000 (7.5) use float16, which needs loss scaling to avoid underflow.
Apple Silicon (mps) and CPU run in float32.
"""
import contextlib

import torch


class Precision:
    def __init__(self, dev):
        self.dev = dev
        self.enabled = dev.type == "cuda"
        self.dtype = torch.bfloat16
        if self.enabled and torch.cuda.get_device_capability(dev)[0] < 8:
            self.dtype = torch.float16
        self.scaled = self.enabled and self.dtype == torch.float16

    def autocast(self):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(self.dev.type, dtype=self.dtype)

    def scaler(self):
        return torch.amp.GradScaler("cuda", enabled=self.scaled)

    def describe(self):
        if not self.enabled:
            return f"{self.dev.type}, float32"
        return f"{torch.cuda.get_device_name(self.dev)}, {self.dtype}"


def step(scaler, loss, opt):
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
