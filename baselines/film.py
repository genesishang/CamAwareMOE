"""ResNet-50 + FiLM: one network that reads the camera settings the way the MoE does (EXPERIMENT_CHOICES.md 17).

The question it answers: if the MoE beats ResNet-50, is that the experts, or only the camera settings it trains with?
This model gets the same settings, through the same embedding and the same training recipe, without experts.

    trunk      ResNet-50 stem .. layer3 (ImageNet weights), as the MoE's
    settings   e = f * MLP(s) + (1 - f) * m, exactly the MoE's embedding (moe.MoE.embed): s = log2 ISO / shutter /
               aperture standardised over ImageNet-ES's grid, f = 1 when known and used, m a learned "missing" vector
    FiLM       after layer3 and after layer4: h * (1 + gamma(e)) + beta(e), per channel. gamma and beta come from a
               linear layer that starts at zero, so the untrained model is exactly ResNet-50 (any difference from it
               comes from the settings)
    output     layer4 -> FiLM -> average pool -> a new 2048 -> 200 layer

model(x) is f = 0 for every photo, as the MoE: every test is scored without settings (VizWiz has none).
forward_full(x, settings, has) reads them: training's teacher pass and the upper-bound test (es_test_manual_settings).

film_loss() trains it like the MoE (moe.moe_loss) minus the router's terms (gate KL, load balancing):
    settings="kl"       the default: photos with settings run twice, a teacher (f = 1) and a student (f = 0); CE on
                        both, plus KL(teacher || student) on the class outputs, the teacher detached
    settings="dropout"  one pass; f = 1 for half the photos with settings (at random), no KL (as the MoE's 9b)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .moe import SETTINGS_MEAN, SETTINGS_STD, MoE, _kl, settings_from_info

FILM_SETTINGS = ("kl", "dropout")


class FiLMResNet(nn.Module):
    def __init__(self, num_classes=200, pretrained=True, emb_dim=64, seed=0):
        super().__init__()
        r = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.layer4 = r.layer4
        self.fc = nn.Linear(2048, num_classes)
        self.settings_mlp = nn.Sequential(nn.Linear(3, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.missing = nn.Parameter(torch.randn(emb_dim, generator=torch.Generator().manual_seed(seed)) * 0.02)
        self.film3 = nn.Linear(emb_dim, 2 * 1024)
        self.film4 = nn.Linear(emb_dim, 2 * 2048)
        for lin in (self.film3, self.film4):   # gamma = beta = 0: starts as plain ResNet-50
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.register_buffer("s_mean", torch.tensor(SETTINGS_MEAN))
        self.register_buffer("s_std", torch.tensor(SETTINGS_STD))

    embed = MoE.embed   # the MoE's settings embedding, the same code

    def new_parameters(self):
        """The layers that don't come from ImageNet (they get the higher learning rate)."""
        return [*self.fc.parameters(), *self.settings_mlp.parameters(), self.missing, *self.film3.parameters(),
                *self.film4.parameters()]

    @staticmethod
    def _film(h, lin, e):
        gamma, beta = lin(e).chunk(2, 1)
        return h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]

    def head(self, h, settings=None, has=None):
        """Everything after the trunk: {logits}. settings: (B, 3) or None (f = 0 for all); has: (B,) 0/1."""
        b = h.shape[0]
        if settings is None or has is None:
            settings = torch.full((b, 3), float("nan"), device=h.device)
            has = torch.zeros(b, device=h.device)
        e = self.embed(settings.to(h.device), has.to(h.device))
        h = self._film(self.layer4(self._film(h, self.film3, e)), self.film4, e)
        return {"logits": self.fc(torch.flatten(F.adaptive_avg_pool2d(h, 1), 1))}

    def forward_full(self, x, settings=None, has=None):
        return self.head(self.trunk(x), settings, has)

    def forward(self, x):
        return self.forward_full(x)["logits"]


def film_loss(model, images, labels, info, ce, settings="kl", generator=None):
    """One batch's loss. Returns (loss, student output, {term: value}); the student is f = 0, as at test time
    (dropout's one pass)."""
    assert settings in FILM_SETTINGS, settings
    device = images.device
    h = model.trunk(images)
    s, has = settings_from_info(info, device)
    if settings == "dropout":
        f = has * (torch.rand(has.shape, generator=generator).to(device) < 0.5).float()
    else:
        f = torch.zeros_like(has)
    out = model.head(h, s, f)
    loss = ce(out["logits"], labels)
    parts = {"ce": loss.item()}
    if settings == "kl" and has.any():
        idx = has.nonzero().squeeze(1)
        teacher = model.head(h[idx], s[idx], torch.ones_like(idx, dtype=torch.float32))
        t_ce = ce(teacher["logits"], labels[idx])
        kl_logits = _kl(F.log_softmax(out["logits"][idx], 1), F.log_softmax(teacher["logits"], 1))
        loss = loss + t_ce + kl_logits
        parts.update(teacher_ce=t_ce.item(), kl_logits=kl_logits.item())
    return loss, out, parts
