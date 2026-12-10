"""The camera-aware mixture of experts (EXPERIMENT_CHOICES.md 13).

    shared trunk     ResNet-50 stem .. layer3 (ImageNet weights)
    4 experts        each a copy of ResNet-50's layer4 (nudged a little, so they don't start identical) + a new
                     2048 -> 200 layer
    settings         e = f * MLP(s) + (1 - f) * m: s = (log2 ISO, log2 shutter, log2 aperture), standardised over
                     ImageNet-ES's settings grid; f = 1 when the photo's settings are known and used, else 0; m is a
                     learned "settings missing" vector
    router           [pooled layer3 features ; e] -> MLP -> softmax over the 4 experts; the top 2 are kept and
                     rescaled to sum to 1
    output           w1 * logits1 + w2 * logits2 (each image runs only its 2 experts)
    gates="fixed"    no router: every expert runs, each with weight 1/4 (row 8)

model(x) is f = 0 for every photo: how every test is scored (settings are never read at test time, 1.4).
model.forward_full(x, settings, has) also returns the gate probabilities and weights; training and the upper-bound
test (ES-test manual with the real settings) use it.

moe_loss() is the training loss for one batch, for every variant of the experiment table:
    settings="kl"       the default: photos with settings run twice, a teacher (f = 1) and a student (f = 0); CE on
                        both, plus KL(teacher || student) on the class outputs and (x kl_gate_weight) on the gates,
                        the teacher detached. Photos without settings: the student only.
    settings="dropout"  one pass; f = 1 for half the photos with settings (at random), no KL (row 9b)
    settings="none"     one pass, f = 0 for every photo (row 9a)
    flaw_labels=True    plus a router CE to the hand-assigned expert of each named flaw (row 9c)
    flaw_teacher=True   plus a router CE to the soft target of each ES photo's BLV flaws (row blv, baselines.es_flaws:
                        clean e0, blur e1, framing e2, rotation / obscured e3; several flaws share the target evenly)
    flaw_routing="hard" hard routing (row hard, EXPERIMENT_CHOICES.md 19): each ES photo with known BLV flaws goes only
                        to its flaws' experts (the flaw teacher's mapping and split), the router's choice overridden;
                        the router learns to copy that choice (CE, weight HARD_ROUTE_WEIGHT). Photos without a target
                        (Tiny, synthetic) are routed by the router, and only they count for load balancing. At test
                        the router routes alone.
plus a load-balancing loss (Switch Transformer style) whenever the router is used.

Soft vs hard: flaw_labels and flaw_teacher are soft (an extra loss pulls the router; the router still picks the
experts in training). flaw_routing="hard" sets the experts from the labels in training.

Against expert collapse (one expert takes nearly every photo; EXPERIMENT_CHOICES.md 20, row cfix), all off by default:
    shared_head=True    MoE(...): the 4 experts share one 2048 -> 200 layer, so none starts with a useless random head.
                        It is linear and the top-2 weights sum to 1, so blending the experts' logits is the same as
                        blending their features and applying the one layer.
    dense=True          moe_loss(): the fixed 1/4 gates for this batch, every expert trained (train.py's warm-up
                        epochs); no router, no settings, no balancing.
    importance_weight   plus CV^2 of each expert's summed gate probability over the batch (Shazeer et al. 2017)
    router_noise        sigma: Gaussian noise on the router's logits before the softmax and top 2, training only
                        (one draw per photo, shared by its teacher and student passes)
    capacity            c >= 1: an expert takes at most ceil(c x B x 2 / 4) of a batch's top-2 slots; a photo whose
                        choice is full goes to its next-ranked expert with room. Training only (0 = off).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .augment import ES_APERTURE, ES_ISO, ES_SHUTTER
from .es_flaws import TEACHER_EXPERT, teacher_targets

N_EXPERTS = 4
TOP_K = 2
# Experts are e0-e3. Only row 9c gives them meanings, through its hand labels: e0 clean, e1 light (dark / bright),
# e2 blur, e3 geometry (framing / rotation / obscured) (EXPERIMENT_CHOICES.md 13).
EXPERT_NAMES = [f"e{k}" for k in range(N_EXPERTS)]
FLAW_EXPERT = {"clean": 0, "dark": 1, "bright": 1, "blur": 2, "framing": 3, "rotation": 3, "obscured": 3}
GATES = ("router", "fixed")
SETTINGS = ("kl", "dropout", "none")
FLAW_ROUTING = ("off", "hard")
HARD_ROUTE_WEIGHT = 1.0   # the router's CE to the assigned experts under hard routing: it has to route alone at test


def _log2_stats(values):
    logs = [math.log2(v) for v in values]
    mean = sum(logs) / len(logs)
    return mean, math.sqrt(sum((x - mean) ** 2 for x in logs) / len(logs))


# log2 of ISO, shutter (s) and aperture (f-number) are standardised with ImageNet-ES's own grid: fixed numbers, the
# same for every run and every data set.
SETTINGS_MEAN, SETTINGS_STD = zip(*(_log2_stats(v) for v in (ES_ISO, ES_SHUTTER, ES_APERTURE)), strict=True)


class Expert(nn.Module):
    def __init__(self, layer4, num_classes):
        super().__init__()
        self.layer4 = layer4
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, h):
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(self.layer4(h), 1), 1))


class MoE(nn.Module):
    def __init__(self, num_classes=200, pretrained=True, gates="router", nudge=0.01, emb_dim=64, seed=0,
                 shared_head=False):
        super().__init__()
        assert gates in GATES, gates
        self.gates = gates
        self.shared_head = shared_head
        r = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.experts = nn.ModuleList(Expert(copy.deepcopy(r.layer4), num_classes) for _ in range(N_EXPERTS))
        if shared_head:
            # one layer, the same module in every expert: expert(h) still answers alone (expert_check, gradcam)
            fc = self.experts[0].fc
            for e in self.experts[1:]:
                e.fc = fc
        if nudge:
            # Every expert starts from the same layer4: a small random nudge (nudge x each weight tensor's own spread)
            # lets them grow apart. Seeded, so a run is repeatable; BatchNorm statistics are left alone.
            g = torch.Generator().manual_seed(10_000 + seed)
            with torch.no_grad():
                for e in self.experts:
                    for p in e.layer4.parameters():
                        if p.dim() > 1:
                            p.add_(torch.randn(p.shape, generator=g) * nudge * p.std())
        self.settings_mlp = nn.Sequential(nn.Linear(3, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))
        self.missing = nn.Parameter(torch.randn(emb_dim, generator=torch.Generator().manual_seed(seed)) * 0.02)
        self.router = nn.Sequential(nn.Linear(1024 + emb_dim, 256), nn.ReLU(), nn.Linear(256, N_EXPERTS))
        self.register_buffer("s_mean", torch.tensor(SETTINGS_MEAN))
        self.register_buffer("s_std", torch.tensor(SETTINGS_STD))

    def new_parameters(self):
        """The layers that don't come from ImageNet (they get the higher learning rate); a shared head counted once."""
        heads = list({id(e.fc): e.fc for e in self.experts}.values())
        return [*(p for fc in heads for p in fc.parameters()), *self.router.parameters(),
                *self.settings_mlp.parameters(), self.missing]

    def embed(self, settings, has):
        """e = f * MLP(s) + (1 - f) * m. settings: (B, 3) ISO, shutter, aperture (NaN when unknown); has: (B,) 0/1."""
        f = has.float().unsqueeze(1)
        z = (torch.log2(settings.clamp_min(1e-12)) - self.s_mean) / self.s_std
        z = torch.where(f > 0, torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(z))
        return f * self.settings_mlp(z) + (1 - f) * self.missing

    def dense(self, h):
        """Every expert at 1/4 (gates="fixed", and the warm-up epochs)."""
        logits = torch.stack([e(h) for e in self.experts], 1).mean(1)
        even = torch.full((h.shape[0], N_EXPERTS), 1 / N_EXPERTS, device=h.device)
        return {"logits": logits, "probs": even, "weights": even}

    def head(self, h, settings=None, has=None, force=None, noise=None, capacity=0.0):
        """Everything after the trunk: {logits, probs (full softmax over the experts), weights (top 2, rescaled)}.
        force: (B, N_EXPERTS) gate weights that replace the router's for the rows that aren't all 0 (hard routing);
        probs stay the router's own. noise: (B, N_EXPERTS) added to the router's logits (noisy routing; probs are
        the noisy ones). capacity: c > 0 caps each expert's top-2 slots in this batch (capacity_top_k)."""
        b = h.shape[0]
        if self.gates == "fixed":
            return self.dense(h)
        if settings is None or has is None:
            settings = torch.full((b, 3), float("nan"), device=h.device)
            has = torch.zeros(b, device=h.device)
        e = self.embed(settings.to(h.device), has.to(h.device))
        scores = self.router(torch.cat([h.mean((2, 3)), e], 1))
        if noise is not None:
            scores = scores + noise.to(device=scores.device, dtype=scores.dtype)
        probs = F.softmax(scores, 1)
        if capacity:
            top = torch.where(capacity_top_k(probs.detach(), capacity), probs, torch.zeros_like(probs))
            weights = top / top.sum(1, keepdim=True)
        else:
            top, idx = probs.topk(TOP_K, 1)
            weights = torch.zeros_like(probs).scatter(1, idx, top / top.sum(1, keepdim=True))
        if force is not None:
            force = force.to(device=h.device, dtype=weights.dtype)
            weights = torch.where((force.sum(1) > 0).unsqueeze(1), force, weights)
        logits = None
        for k, expert in enumerate(self.experts):
            sel = (weights[:, k] > 0).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            out = weights[sel, k, None] * expert(h[sel])
            if logits is None:
                logits = torch.zeros(b, out.shape[1], device=h.device, dtype=out.dtype)
            logits = logits.index_add(0, sel, out)
        return {"logits": logits, "probs": probs, "weights": weights}

    def forward_full(self, x, settings=None, has=None):
        return self.head(self.trunk(x), settings, has)

    def forward(self, x):
        return self.forward_full(x)["logits"]


def capacity_slots(b, capacity):
    """Top-2 slots one expert may take in a batch of b: ceil(c x b x 2 / 4), at least 2 so a small batch still fits."""
    return max(TOP_K, math.ceil(capacity * b * TOP_K / N_EXPERTS))


def capacity_top_k(probs, capacity):
    """(B, N_EXPERTS) bool: each photo's 2 experts when no expert takes more than capacity_slots of the batch.
    Rank by rank, each expert serves the photos that want it most confidently first; a photo whose expert is full
    moves on to its next-ranked expert. With c >= 1 there is always room for every photo's 2 slots."""
    cap = capacity_slots(probs.shape[0], capacity)
    order = probs.argsort(1, descending=True)
    chosen = torch.zeros_like(probs, dtype=torch.bool)
    load = [0] * N_EXPERTS
    for rank in range(N_EXPERTS):
        need = chosen.sum(1) < TOP_K
        if not need.any():
            break
        for k in range(N_EXPERTS):
            cand = (need & (order[:, rank] == k)).nonzero().squeeze(1)
            room = cap - load[k]
            if cand.numel() == 0 or room <= 0:
                continue
            cand = cand[probs[cand, k].argsort(descending=True)][:room]
            chosen[cand, k] = True
            load[k] += cand.numel()
    short = chosen.sum(1) < TOP_K   # rare (c close to 1): the only room left is on an expert the photo already has
    if short.any():                 # then its best experts not yet chosen, over the cap
        rest = probs.masked_fill(chosen, -1.0)[short]
        extra = torch.zeros_like(rest, dtype=torch.bool)
        for row, n in enumerate((TOP_K - chosen[short].sum(1)).tolist()):
            extra[row, rest[row].topk(n).indices] = True
        chosen[short] |= extra
    return chosen


def settings_from_info(info, device=None):
    """(settings (B, 3), has (B,)) from a batch's info lists (NaN / 0 where unknown)."""
    s = torch.tensor([[float(a), float(b), float(c)] for a, b, c in
                      zip(info["iso"], info["shutter"], info["aperture"], strict=True)], dtype=torch.float32)
    has = torch.tensor([float(x) for x in info["has_settings"]], dtype=torch.float32)
    has = has * torch.isfinite(s).all(1).float()   # settings marked known but not finite: treated as missing
    return s.to(device), has.to(device)


def flaw_targets(info):
    """Row 9c's router targets: the expert of each image's named flaw, -1 where there's none. Synthetic and ES images
    count only when they got a named flaw on top (their 'clean' means 'no damage of ours', not a clean photo)."""
    out = []
    for flaw, source in zip(info["flaw"], info.get("source", ["tiny"] * len(info["flaw"])), strict=True):
        ok = flaw in FLAW_EXPERT and (flaw != "clean" or source == "tiny")
        out.append(FLAW_EXPERT[flaw] if ok else -1)
    return torch.tensor(out)


def balance_loss(probs, weights):
    """Switch Transformer's load balancing: N x sum_k (share of top-2 slots on k) x (mean gate probability of k)."""
    share = (weights > 0).float().mean(0) / TOP_K
    return N_EXPERTS * (share * probs.mean(0)).sum()


def importance_loss(probs):
    """Shazeer et al. (2017): CV^2 of each expert's summed gate probability over the batch. 0 when every expert gets
    the same total weight, large when one takes it all; unlike balance_loss, all of it is differentiable."""
    imp = probs.sum(0)
    return imp.var(unbiased=False) / imp.mean().pow(2).clamp_min(1e-12)


def _kl(student_logp, teacher_logp):
    return F.kl_div(student_logp, teacher_logp.detach(), log_target=True, reduction="batchmean")


def moe_loss(model, images, labels, info, ce, settings="kl", flaw_labels=False, kl_gate_weight=1.0,
             balance_weight=0.01, flaw_weight=0.1, generator=None, flaw_teacher=False, flaw_routing="off",
             dense=False, importance_weight=0.0, router_noise=0.0, capacity=0.0):
    """One batch's loss. Returns (loss, student output, {term: value}) (the student is f = 0, as at test time;
    dropout's one pass). dense: every expert at 1/4 for this batch (the warm-up epochs)."""
    assert settings in SETTINGS, settings
    assert flaw_routing in FLAW_ROUTING, flaw_routing
    device = images.device
    h = model.trunk(images)
    if model.gates == "fixed" or dense:
        out = model.dense(h)
        loss = ce(out["logits"], labels)
        return loss, out, {"ce": loss.item()}
    s, has = settings_from_info(info, device)
    noise = None
    if router_noise:
        noise = (torch.randn((len(labels), N_EXPERTS), generator=generator) * router_noise).to(device)
    force, forced = None, None
    if flaw_routing == "hard":
        force, forced = teacher_targets(info)
        force, forced = force.to(device), forced.to(device)
    if settings == "dropout":
        keep = torch.rand(has.shape, generator=generator).to(device) < 0.5
        f = has * keep.float()
    else:
        f = torch.zeros_like(has)
    out = model.head(h, s, f, force, noise, capacity)
    loss = ce(out["logits"], labels)
    parts = {"ce": loss.item()}
    if settings == "kl" and has.any():
        idx = has.nonzero().squeeze(1)
        teacher = model.head(h[idx], s[idx], torch.ones_like(idx, dtype=torch.float32),
                             None if force is None else force[idx], None if noise is None else noise[idx], capacity)
        t_ce = ce(teacher["logits"], labels[idx])
        kl_logits = _kl(F.log_softmax(out["logits"][idx], 1), F.log_softmax(teacher["logits"], 1))
        kl_gates = _kl(torch.log(out["probs"][idx].clamp_min(1e-8)), torch.log(teacher["probs"].clamp_min(1e-8)))
        loss = loss + t_ce + kl_logits + kl_gate_weight * kl_gates
        parts.update(teacher_ce=t_ce.item(), kl_logits=kl_logits.item(), kl_gates=kl_gates.item())
    if forced is None:
        bal = balance_loss(out["probs"], out["weights"])
    elif (~forced).any():
        # hard routing: only the photos the router routes count (the forced ones follow their labels)
        bal = balance_loss(out["probs"][~forced], out["weights"][~forced])
    else:
        bal = torch.zeros((), device=device)
    loss = loss + balance_weight * bal
    parts["balance"] = bal.item()
    if importance_weight:
        routed = out["probs"] if forced is None else out["probs"][~forced]
        imp = importance_loss(routed) if len(routed) else torch.zeros((), device=device)
        loss = loss + importance_weight * imp
        parts["importance"] = imp.item()
    if forced is not None and forced.any():
        # the router learns to copy the hard assignment: soft CE to the assigned experts, full 4-way softmax
        rt = -(force[forced] * torch.log(out["probs"][forced].clamp_min(1e-8))).sum(1).mean()
        loss = loss + HARD_ROUTE_WEIGHT * rt
        parts["hard_route"] = rt.item()
    if flaw_labels:
        target = flaw_targets(info).to(device)
        named = target >= 0
        if named.any():
            fl = F.nll_loss(torch.log(out["probs"][named].clamp_min(1e-8)), target[named])
            loss = loss + flaw_weight * fl
            parts["flaw"] = fl.item()
    if flaw_teacher:
        target, named = teacher_targets(info)
        target, named = target.to(device), named.to(device)
        if named.any():
            # soft cross-entropy: -sum_k t_k log p_k, over the student's (f = 0) full 4-way gate softmax
            ft = -(target[named] * torch.log(out["probs"][named].clamp_min(1e-8))).sum(1).mean()
            loss = loss + flaw_weight * ft
            parts["flaw_teacher"] = ft.item()
    return loss, out, parts


def grad_norms(model):
    """After backward(): the gradient norm of each expert (layer4 + fc; layer4 only with a shared head, which every
    expert would otherwise count) and of the router, (N_EXPERTS + 1,) on the model's device (no sync, so it can be
    summed every step). An expert no photo of the batch was sent to has 0."""
    def norm(params):
        sq = [p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None]
        return torch.stack(sq).sum().sqrt() if sq else torch.zeros((), device=next(model.parameters()).device)
    own = (lambda e: e.layer4.parameters()) if getattr(model, "shared_head", False) else (lambda e: e.parameters())
    return torch.stack([*(norm(own(e)) for e in model.experts), norm(model.router.parameters())])


def routing_key(flaw, source):
    """How routing statistics group the training images: the flaw for Tiny and ES photos, 'synthetic' (+ its
    geometric flaw) for the extra sets. ES photos with BLV flaws (baselines.es_flaws) are es:<flaws> (es:clean,
    es:blur+framing), apart from Tiny's flaws."""
    if source == "extra":
        return "synthetic" if flaw == "clean" else f"synthetic+{flaw}"
    if source == "es" and not flaw.startswith("es_"):
        return f"es:{flaw}"
    return flaw


class RoutingStats:
    """Per group of images (routing_key): how often each expert was the top-1 choice, and how often each was in the
    top 2 overall. Shows whether the experts specialised, without using the flaw labels for training.

    For ES photos with BLV flaws (baselines.es_flaws) also: top-1 per single flaw (a blur+framing photo counts for
    both blur and framing), per capture (auto / manual), and teacher_hit, the share whose top-1 is one of the
    experts the flaw teacher's mapping gives it (measured in every run, so runs with and without the teacher
    compare)."""

    def __init__(self):
        self.top1, self.slots, self.n = {}, torch.zeros(N_EXPERTS), 0
        self.by_flaw, self.by_capture, self.hit = {}, {}, [0, 0]

    def add(self, out, info):
        w = out["weights"].detach().cpu()
        self.slots += (w > 0).float().sum(0)
        self.n += len(w)
        first = out["probs"].detach().cpu().argmax(1).tolist()
        sources = info.get("source", ["tiny"] * len(first))
        captures = info.get("capture", [""] * len(first))
        for k, flaw, src, cap in zip(first, info["flaw"], sources, captures, strict=True):
            self.top1.setdefault(routing_key(flaw, src), [0] * N_EXPERTS)[k] += 1
            if src != "es" or flaw.startswith("es_"):
                continue
            names = flaw.split("+")
            for f in names:
                self.by_flaw.setdefault(f, [0] * N_EXPERTS)[k] += 1
            self.by_capture.setdefault(f"es_{cap}", [0] * N_EXPERTS)[k] += 1
            if all(f in TEACHER_EXPERT for f in names):
                self.hit[0] += k in {TEACHER_EXPERT[f] for f in names}
                self.hit[1] += 1

    def summary(self):
        def shares(groups):
            return {g: {n: round(c / sum(cs), 4) for n, c in zip(EXPERT_NAMES, cs, strict=True)}
                    for g, cs in sorted(groups.items())}
        load = (self.slots / max(1, self.n * TOP_K)).tolist()
        out = {"expert_load": {n: round(v, 4) for n, v in zip(EXPERT_NAMES, load, strict=True)},
               "top1_by_group": shares(self.top1)}
        if self.hit[1]:
            out.update(es_top1_by_flaw=shares(self.by_flaw), es_top1_by_capture=shares(self.by_capture),
                       teacher_hit=round(self.hit[0] / self.hit[1], 4))
        return out
