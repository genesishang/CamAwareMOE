"""Did the MoE's experts learn? Each expert on its own, and how far each moved from where it started.

    python -m baselines.expert_check                                 # rows 2d, 3d, 4d, seed 0 (best.pt)
    python -m baselines.expert_check --rows 20d 21d 22d --seed 1     # any MoE rows of the table
    python -m baselines.expert_check --run <run folder> --run <...>  # or any run folders
    python -m baselines.expert_check --limit 500                     # a quick look: 500 photos per set
    python -m baselines.expert_check --rows 2d 20d --seed 0 1        # and whether seeds 0 and 1 route the same way
    # row unseen (EXPERIMENT_CHOICES.md 16): routing on the 55 VizWiz classes, against row blv on the same photos
    python -m baselines.expert_check --rows blv_d blv_t unseen_d unseen_t --seed 0 1 2 --classes 55 --vizwiz
    # row hard (EXPERIMENT_CHOICES.md 19): no flaw labels vs soft vs hard routing, on the same photos
    python -m baselines.expert_check --rows blv_d blv_t hard_t --seed 0 1 2

1. Each expert alone, on the validation data training already scores every epoch (never the test sets):
   Tiny held-out (role=tune) clean, the same photos with fixed damage (seed 123, as baselines.train), and the
   ES-tune sample (es_tune_sample: about 2,000 manual + 1,000 auto). Every photo goes through all 4 experts, each
   answering alone (its own layer4 + fc on the shared trunk), and through the MoE as a whole (f = 0, as at test
   time). Per set: each expert's accuracy (chance is 1 / 200 = 0.5%), the MoE's, the router's top-1 share and mean
   gate weight per expert, "any expert right" (what a perfect router could reach) and how often each expert gives
   the same answer as the MoE.

2. How far each expert moved. The starting weights are rebuilt exactly: ImageNet's layer4 plus the seeded nudge
   (moe.py; the run's seed and nudge are in the checkpoint's model_kwargs). Per expert: ||W - W0|| / ||W0|| over
   layer4's weights, and per block (layer4.0 / .1 / .2); the shared trunk's for comparison. Near 0 = the expert got
   almost no gradient. The fc heads start from a random draw that can't be rebuilt (train.py seeds no global
   generator), so for them: each head's weight norm and the distance between heads. Skipped for runs trained
   --no-pretrained (their start can't be rebuilt either).

3. Did the router split the photos by flaw? (no flaw labels in training, except 9c and the flaw teacher.) The
   router's top-1 expert against each photo's flaw, on holdout_damaged (Tiny, fixed damage) and es_blv (the ES-tune
   photos with BLV flaws at the VizWiz rates, baselines.es_flaws, fixed per photo with seed 123; a combination such
   as blur+framing counts as its own label). Per set: NMI = I(E; F) / mean(H(E), H(F)) (0: routing ignores the
   flaw, 1: the flaw decides the expert); I / H(E), the share of the routing the flaw explains; the NMI of 200
   shuffles of the flaws (mean, 95th percentile, and p, the share at least as high as the real one), what chance
   alone gives on a set this size; and the counts table (expert x flaw). For 9c (--moe-flaw-labels), the flaw
   teacher (--moe-flaw-teacher) and hard routing (--moe-flaw-routing hard) the router was trained on these flaws:
   a high NMI there is a sanity check, not a finding. es_blv is skipped if configs/baselines/es_blv_rates.json isn't
   there and the run has no rates of its own.

4. With several seeds (--seed 0 1): do the seeds split the same way? NMI between two seeds' top-1 experts on the same
   photos (expert numbers can differ between seeds; NMI doesn't care), in each seed's summary.

5. What does the routing follow? The router's top-1 against each label a photo has, on every set: its flaw (the
   flaw sets), its camera condition (ES sets: capture / light / setting, e.g. manual/l2/param_7) and its class.
   Labels with many values (200 or 55 classes) get a higher NMI by chance alone on a finite set, so the column to
   compare across labels is "above chance": (I - the mean I of 200 shuffles) / H(E), the share of the routing the
   label explains beyond what shuffled labels of the same kind would.

--classes 55: only photos of the 55 classes VizWiz shares with Tiny (Tiny held-out and ES-tune; ES-tune in full, not
the ~3,000 sample, as the 55 have fewer photos), written to expert_check_55/ so the default check stays. For a run
trained without them (--classes no_vizwiz, row unseen) these are classes the router never saw: its accuracy there is
near 0 by design and only the routing counts.
--vizwiz: also the real VizWiz photos (2,397, all of the 55 classes; baselines.data.vizwiz_rows), their flaw the
photo's quality flags (BLR|FRM, none; photos without flags are left out of the flaw label). Routing only: no
accuracy is reported for them (that's baselines.test's VizWiz score), and nothing is picked from them.

Writes into each run folder, expert_check/ (expert_check_55/ with --classes 55): summary.json and summary.md.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from camawaremoe.utils.device import pick_device

from .common import runs_dir
from .data import (
    ESIndexed,
    TinyAugmented,
    VizWizCls,
    collate,
    es_rows,
    es_tune_sample,
    make_transform,
    tiny_from_index,
    vizwiz_rows,
)
from .es_flaws import load_rates
from .gradcam import DEFAULT_ROWS
from .models import build_model
from .moe import EXPERT_NAMES, N_EXPERTS

CHANCE = 100 / 200
FLAW_SETS = ("holdout_damaged", "es_blv", "vizwiz")   # the sets whose photos carry a flaw: routing_info on these
ES_SETS = ("es_tune", "es_blv")             # the sets with a camera condition (capture / light / setting)
ROUTING_ONLY = ("vizwiz",)                  # sets whose accuracy isn't reported (a test set: routing only)
UNKNOWN_FLAW = "unknown"                    # VizWiz photos without quality flags: left out of the flaw label
DAMAGE_SEED = 123                           # fixed damage, as baselines.train's held-out check
SHUFFLES = 200


# --------------------------------------------------------------------------
# 1. Each expert alone
# --------------------------------------------------------------------------
@torch.no_grad()
def expert_outputs(model, x):
    """One batch: {expert_pred: (B, K), pred: (B,), probs, weights: (B, K)}, f = 0 as at test time."""
    h = model.trunk(x)
    out = model.head(h)
    expert_pred = torch.stack([e(h).argmax(1) for e in model.experts], 1)
    return {"expert_pred": expert_pred, "pred": out["logits"].argmax(1), "probs": out["probs"],
            "weights": out["weights"]}


def score_set(model, loader, device, group_key=None):
    """Run every batch; returns ({"all": scores, <group>: scores}, top-1 expert per photo (numpy), group per photo
    (groups from info[group_key], if given), and each photo's labels for section 5: {"class": [...], "camera": [...]}
    (camera: capture/light/setting, ES photos only; "" for others))."""
    model.eval()
    parts = {"label": [], "expert_pred": [], "pred": [], "probs": [], "weights": [], "group": [], "camera": []}
    for images, labels, info in loader:
        res = expert_outputs(model, images.to(device))
        parts["label"].append(labels)
        for k in ("expert_pred", "pred", "probs", "weights"):
            parts[k].append(res[k].float().cpu())
        parts["group"] += info[group_key] if group_key else [None] * len(labels)
        parts["camera"] += [f"{c}/{lt}/{pm}" if c else "" for c, lt, pm in
                            zip(info.get("capture", [""] * len(labels)), info.get("light", [""] * len(labels)),
                                info.get("param", [""] * len(labels)), strict=True)]
    cat = {k: torch.cat(v) for k, v in parts.items() if k not in ("group", "camera")}
    groups = parts["group"]
    out = {"all": scores(cat, torch.ones(len(groups), dtype=torch.bool))}
    for g in sorted({g for g in groups if g is not None}):
        out[g] = scores(cat, torch.tensor([x == g for x in groups]))
    labels = {"class": [str(x) for x in cat["label"].tolist()], "camera": parts["camera"]}
    return out, cat["probs"].argmax(1).numpy(), groups, labels


def scores(cat, keep):
    """Accuracies (%) and router use for the photos in keep (a bool mask)."""
    label = cat["label"][keep]
    ep, pred = cat["expert_pred"][keep].long(), cat["pred"][keep].long()
    probs, weights = cat["probs"][keep], cat["weights"][keep]
    n = len(label)
    if n == 0:
        return {"n": 0}
    right = ep == label[:, None]
    pct = lambda t: round(100 * float(t.float().mean()), 2)   # noqa: E731
    top1 = probs.argmax(1)
    return {
        "n": n,
        "moe_accuracy": pct(pred == label),
        "expert_accuracy": {e: pct(right[:, k]) for k, e in enumerate(EXPERT_NAMES)},
        "any_expert_right": pct(right.any(1)),
        "agrees_with_moe": {e: pct(ep[:, k] == pred) for k, e in enumerate(EXPERT_NAMES)},
        "router_top1_share": {e: pct(top1 == k) for k, e in enumerate(EXPERT_NAMES)},
        "mean_weight": {e: round(float(weights[:, k].mean()), 4) for k, e in enumerate(EXPERT_NAMES)},
    }


# --------------------------------------------------------------------------
# 3. Did the router split the photos by flaw? (and 4. do seeds agree)
# --------------------------------------------------------------------------
def entropy_bits(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0   # + 0.0: one value left gives 0, not -0


def nmi_from_table(table):
    """(NMI, I in bits, H(rows), H(columns)) of a counts table; NMI = I / mean(H(rows), H(columns)), 0 if both are 0."""
    table = np.asarray(table, dtype=float)
    h_r, h_c = entropy_bits(table.sum(1)), entropy_bits(table.sum(0))
    mi = max(h_r + h_c - entropy_bits(table.ravel()), 0.0)
    denom = (h_r + h_c) / 2
    return (mi / denom if denom > 0 else 0.0), mi, h_r, h_c


def routing_info(expert, labels, shuffles=SHUFFLES, seed=0, n_experts=N_EXPERTS):
    """How much the labels tell about the top-1 expert (expert: ints in [0, n_experts), labels: one per photo).
    NMI, I / H(E), the NMI of shuffled labels (chance on a set this size) and the counts table {label: per expert}.
    experts_used: how many experts are anyone's top-1; under 2 the router has collapsed and NMI isn't defined (it
    reads 0, but there is no routing for the labels to explain), so defined is False."""
    expert = np.asarray(expert, dtype=int)
    names, y = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
    if len(expert) != len(y):
        raise ValueError(f"{len(expert)} experts but {len(y)} labels")
    if len(y) == 0:
        return {"n": 0}

    def table_of(lab):
        return np.bincount(expert * len(names) + lab, minlength=n_experts * len(names)).reshape(n_experts, len(names))

    table = table_of(y)
    nmi, mi, h_e, h_y = nmi_from_table(table)
    rng = np.random.default_rng(seed)
    null_full = np.array([nmi_from_table(table_of(rng.permutation(y)))[:2] for _ in range(shuffles)]).reshape(-1, 2)
    null, null_mi = null_full[:, 0], null_full[:, 1]
    r = lambda v: round(float(v), 4) + 0.0   # noqa: E731
    used = int((table.sum(1) > 0).sum())
    return {"n": int(len(y)), "experts_used": used, "defined": used >= 2, "n_labels": len(names),
            "nmi": r(nmi), "mi_bits": r(mi), "h_expert_bits": r(h_e), "h_label_bits": r(h_y),
            "share_explained": r(mi / h_e) if h_e > 0 else 0.0,
            # beyond chance: labels with many values explain some routing by chance alone (section 5)
            "share_above_chance": r(max(mi - null_mi.mean(), 0.0) / h_e) if h_e > 0 and shuffles else None,
            "shuffled": {"n": shuffles, "mean": r(null.mean()), "p95": r(np.percentile(null, 95)),
                         "mi_bits_mean": r(null_mi.mean()),
                         "p": r((1 + (null >= nmi - 1e-12).sum()) / (1 + shuffles))} if shuffles else None,
            "table": {str(nm): table[:, j].tolist() for j, nm in enumerate(names)}}


def routing_by(expert, flaw, labels, name):
    """Section 5: {label kind: routing_info} for one set: flaw (flaw sets; photos without one left out), camera (ES
    sets) and class."""
    expert = np.asarray(expert)
    out = {}
    if name in FLAW_SETS:
        keep = np.array([f not in (None, UNKNOWN_FLAW) for f in flaw])
        out["flaw"] = routing_info(expert[keep], np.asarray(flaw, dtype=object)[keep])
    if name in ES_SETS:
        out["camera"] = routing_info(expert, labels["camera"])
    out["class"] = routing_info(expert, labels["class"])
    return out


def sanity_note(cfg):
    """Why a high expert-vs-flaw NMI is expected for this run, or None (the router never saw a flaw label)."""
    if cfg.get("moe_flaw_labels"):
        return "router trained on the flaw labels (9c): a high NMI on holdout_damaged is a sanity check, not a finding"
    if cfg.get("moe_flaw_teacher"):
        return "router trained on the ES photos' BLV flaws (flaw teacher): a high NMI on es_blv is a sanity check, " \
               "not a finding"
    if cfg.get("moe_flaw_routing", "off") == "hard":
        return "router trained to copy the hard flaw routing of the ES photos' BLV flaws: a high NMI on es_blv is a " \
               "sanity check, not a finding"
    return None


def seed_agreement(routes):
    """{run: {set: top-1 experts}} of several seeds of one row -> {"<run a> vs <run b>": {set: routing_info}}, the
    seeds' routings compared photo by photo (no shuffles: two seeds' NMI is read against 0)."""
    out = {}
    for a, b in itertools.combinations(sorted(routes), 2):
        sets = sorted(set(routes[a]) & set(routes[b]))
        out[f"{a} vs {b}"] = {s: routing_info(routes[a][s], routes[b][s], shuffles=0) for s in sets
                              if len(routes[a][s]) == len(routes[b][s])}
    return out


# --------------------------------------------------------------------------
# 2. How far each expert moved
# --------------------------------------------------------------------------
@torch.no_grad()
def rel_change(params, start):
    """||W - W0|| / ||W0|| over the weight tensors (dim > 1) of two matching named-parameter dicts."""
    num = den = 0.0
    for name, w in params.items():
        if w.dim() < 2:
            continue
        w0 = start[name].to(w.device, w.dtype)
        num += float((w - w0).pow(2).sum())
        den += float(w0.pow(2).sum())
    return round((num ** 0.5) / max(den ** 0.5, 1e-12), 6)


def drift(model, start):
    """How far model's experts (and trunk) moved from start (an MoE with the same layout)."""
    out = {"trunk": rel_change(dict(model.trunk.named_parameters()), dict(start.trunk.named_parameters())),
           "experts": {}}
    for ename, e, e0 in zip(EXPERT_NAMES, model.experts, start.experts, strict=True):
        p, p0 = dict(e.layer4.named_parameters()), dict(e0.layer4.named_parameters())
        blocks = sorted({n.split(".")[0] for n in p})
        out["experts"][ename] = {
            "layer4": rel_change(p, p0),
            "blocks": {b: rel_change({n: w for n, w in p.items() if n.split(".")[0] == b}, p0) for b in blocks},
        }
    return out


def heads(model):
    """The fc heads: each one's weight norm, and the distance between each pair (relative to their mean norm)."""
    w = [e.fc.weight.detach().float() for e in model.experts]
    norms = [float(x.norm()) for x in w]
    mean = sum(norms) / len(norms)
    return {"norm": {e: round(n, 4) for e, n in zip(EXPERT_NAMES, norms, strict=True)},
            "pair_distance": {f"{EXPERT_NAMES[i]}-{EXPERT_NAMES[j]}": round(float((w[i] - w[j]).norm()) / mean, 4)
                              for i, j in itertools.combinations(range(N_EXPERTS), 2)}}


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
def blv_rates(cfg):
    """The BLV flaw rates for es_blv: configs/baselines/es_blv_rates.json (the same for every run), else the ones the
    run trained with, else None (es_blv skipped)."""
    try:
        return load_rates()
    except SystemExit:
        return cfg.get("es_flaw_rates_used")


def loaders(args, img_size, rates=None):
    """The validation sets: {name: (loader, group key)}; es_blv only with rates, vizwiz only with --vizwiz. With
    --classes 55 only the 55 VizWiz classes, ES-tune in full."""
    tf = make_transform(img_size)
    _, hold = tiny_from_index(args.index)
    tune = es_tune_sample(index=args.index)
    viz, shared = vizwiz_rows(args.index) if args.vizwiz or args.classes == "55" else ([], [])
    if args.classes == "55":
        keep = set(shared)
        hold = [x for x in hold if x[1] in keep]
        tune = es_rows("tune", index=args.index)
        tune = tune[tune.label.isin(keep)].reset_index(drop=True)
    if args.limit:
        viz = viz[: args.limit]
        hold = hold[:: max(1, len(hold) // args.limit)][: args.limit]
        tune = tune.sample(n=min(args.limit, len(tune)), random_state=0)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    return {"holdout_clean": (DataLoader(TinyAugmented(hold, "clean", tf), **kw), None),
            "holdout_damaged": (DataLoader(TinyAugmented(hold, "mixed", tf, p_clean=0.0, fixed=True,
                                                         seed=DAMAGE_SEED), **kw), "flaw"),
            "es_tune": (DataLoader(ESIndexed(tune, tf), **kw), "capture"),
            **({"es_blv": (DataLoader(ESIndexed(tune, tf, flaw_rates=rates, fixed_seed=DAMAGE_SEED), **kw), "flaw")}
               if rates else {}),
            **({"vizwiz": (DataLoader(VizWizCls(viz, tf), **kw), "flags")} if args.vizwiz else {})}


def run_one(folder, args, device):
    ckpt = torch.load(Path(folder) / args.checkpoint, map_location="cpu")
    if ckpt["model"] != "moe":
        raise SystemExit(f"{folder}: a {ckpt['model']}, not the MoE")
    ckpt_kwargs, cfg = ckpt.get("model_kwargs", {}), ckpt.get("config", {})
    model = build_model("moe", pretrained=False, **ckpt_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    del ckpt
    summary = {"run": Path(folder).name, "checkpoint": args.checkpoint, "gates": model.gates,
               "chance_accuracy": CHANCE, "sets": {}, "routing_info": {}, "routing_by": {},
               "routing_note": sanity_note(cfg), "classes": args.classes, "trained_classes": cfg.get("classes", "all")}
    if args.classes == "55" and cfg.get("classes") == "no_vizwiz":
        summary["classes_note"] = ("trained without these 55 classes: its accuracy here is near 0 by design; only the "
                                   "routing counts")

    rates, routes = blv_rates(cfg), {}
    if not rates:
        summary["routing_info_note"] = "es_blv skipped: no configs/baselines/es_blv_rates.json (python -m " \
                                       "baselines.es_flaws) and the run has no BLV rates of its own"
    for name, (loader, key) in loaders(args, args.img_size or cfg.get("img_size", 224), rates).items():
        res, routes[name], groups, labels = score_set(model, loader, device, key)
        if name not in ROUTING_ONLY:
            summary["sets"][name] = res
        by = routing_by(routes[name], groups, labels, name)
        summary["routing_by"][name] = by
        if "flaw" in by:
            summary["routing_info"][name] = by["flaw"]

    if cfg.get("no_pretrained"):
        summary["drift"] = None
        summary["drift_note"] = "trained --no-pretrained: the starting weights can't be rebuilt"
    else:
        start = build_model("moe", pretrained=True, **ckpt_kwargs).to(device)
        summary["drift"] = drift(model, start)
    summary["heads"] = heads(model)

    write(folder, summary)
    return summary, routes


def out_dir(summary):
    return "expert_check_55" if summary.get("classes") == "55" else "expert_check"


def write(folder, summary, show=True):
    out = Path(folder) / out_dir(summary)
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(summary)
    (out / "summary.md").write_text(md)
    if show:
        print(md, flush=True)


def to_markdown(s):
    lines = [f"# {s['run']} ({s['checkpoint']}, gates {s['gates']})"
             + (" on the 55 VizWiz classes" if s.get("classes") == "55" else ""), ""]
    if s.get("classes_note"):
        lines += [f"**Note:** {s['classes_note']}.", ""]
    lines += [f"## Each expert alone (accuracy %, chance {s['chance_accuracy']}%)", "",
              "| set | n | MoE | " + " | ".join(EXPERT_NAMES) + " | any expert | router top-1 "
              + " / ".join(EXPERT_NAMES) + " |",
              "|---|---|---|" + "---|" * N_EXPERTS + "---|---|"]
    for name, groups in s["sets"].items():
        for g, r in groups.items():
            if not r.get("n"):
                continue
            label = name if g == "all" else f"{name} / {g}"
            lines.append(f"| {label} | {r['n']} | {r['moe_accuracy']} | "
                         + " | ".join(str(r["expert_accuracy"][e]) for e in EXPERT_NAMES)
                         + f" | {r['any_expert_right']} | "
                         + " / ".join(f"{r['router_top1_share'][e]:.0f}" for e in EXPERT_NAMES) + " |")
    lines += ["", "## How far each expert moved (||W - W0|| / ||W0||)", ""]
    if s["drift"] is None:
        lines.append(s["drift_note"])
    else:
        d = s["drift"]
        blocks = sorted(next(iter(d["experts"].values()))["blocks"])
        lines += ["| | layer4 | " + " | ".join(blocks) + " |", "|---|---|" + "---|" * len(blocks)]
        for e, v in d["experts"].items():
            lines.append(f"| {e} | {v['layer4']:.4f} | " + " | ".join(f"{v['blocks'][b]:.4f}" for b in blocks) + " |")
        lines.append(f"| trunk (shared) | {d['trunk']:.4f} |" + " |" * len(blocks))
    h = s["heads"]
    lines += ["", "## fc heads", "", "norm: " + ", ".join(f"{e} {v}" for e, v in h["norm"].items()),
              "", "distance between heads (/ mean norm): "
              + ", ".join(f"{k} {v}" for k, v in h["pair_distance"].items()), ""]
    lines += routing_markdown(s)
    return "\n".join(lines)


def routing_markdown(s):
    """Section 3 (and 4, if the seeds were compared) of summary.md."""
    lines = ["## Did the router split the photos by flaw? (router top-1 vs flaw)", ""]
    if s.get("routing_note"):
        lines += [f"**Sanity check:** {s['routing_note']}.", ""]
    if s.get("routing_info_note"):
        lines += [s["routing_info_note"] + ".", ""]
    lines += ["NMI 0: routing ignores the flaw, 1: the flaw decides the expert. I / H(E): the share of the routing "
              "the flaw explains. Shuffled: the NMI of the same photos with the flaws shuffled (chance); p: the share "
              "of shuffles at least as high.", "",
              "| set | n | NMI | I / H(E) | shuffled mean / 95% | p |", "|---|---|---|---|---|---|"]
    collapsed = []
    for name, r in s.get("routing_info", {}).items():
        if not r.get("n"):
            continue
        if not r.get("defined", True):
            collapsed.append(f"{name} ({r['experts_used']} expert used)")
            lines.append(f"| {name} | {r['n']} | not defined | - | - | - |")
            continue
        sh = r["shuffled"]
        lines.append(f"| {name} | {r['n']} | {r['nmi']:.3f} | {r['share_explained']:.3f} | "
                     f"{sh['mean']:.4f} / {sh['p95']:.4f} | {sh['p']:.3f} |")
    if collapsed:
        lines += ["", "**Router collapsed** on " + ", ".join(collapsed) + ": every photo goes to the same expert, "
                  "so there is no routing for the flaw to explain. NMI isn't defined (not 0 = 'ignores the flaw')."]
    for name, r in s.get("routing_info", {}).items():
        if r.get("n"):
            lines += ["", f"{name}: photos per flaw sent to each expert (top-1)", "",
                      "| flaw | " + " | ".join(EXPERT_NAMES) + " |", "|---|" + "---|" * N_EXPERTS]
            lines += [f"| {f} | " + " | ".join(map(str, c)) + " |" for f, c in r["table"].items()]
    lines += [""] + follows_markdown(s.get("routing_by", {}))
    if s.get("seed_agreement"):
        lines += [""] + seed_markdown(s["seed_agreement"])
    lines.append("")
    return lines


def follows_markdown(by):
    """Section 5 of summary.md: what the routing follows, per set and label."""
    if not by:
        return []
    lines = ["## What does the routing follow? (router top-1 vs flaw, camera condition and class)", "",
             "Above chance: (I - I of shuffled labels) / H(E), the share of the routing the label explains beyond "
             "chance; compare labels by this, not by NMI (labels with many values, like the classes, get a higher "
             "NMI by chance).", "",
             "| set | label | n | values | NMI | I / H(E) | above chance | p |", "|---|---|---|---|---|---|---|---|"]
    for name, kinds in by.items():
        for kind, r in kinds.items():
            if not r.get("n"):
                continue
            if not r.get("defined", True):
                lines.append(f"| {name} | {kind} | {r['n']} | {r['n_labels']} | not defined (collapsed) | - | - | - |")
                continue
            lines.append(f"| {name} | {kind} | {r['n']} | {r['n_labels']} | {r['nmi']:.3f} | "
                         f"{r['share_explained']:.3f} | {r['share_above_chance']:.3f} | {r['shuffled']['p']:.3f} |")
    return lines


def seed_cell(r):
    if not r.get("n"):
        return "-"
    # Both seeds on one expert each: there's nothing to compare (the table's rows are one seed, columns the other).
    if not r["defined"] or sum(1 for c in r["table"].values() if sum(c)) < 2:
        return "not defined (collapsed)"
    return f"{r['nmi']:.3f}"


def seed_markdown(agree):
    sets = list(next(iter(agree.values())))
    lines = ["## Do the seeds split the same way? (NMI between two seeds' top-1, same photos; 0: unrelated, "
             "1: the same split)", "", "| seeds | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for pair, rs in agree.items():
        lines.append(f"| {pair} | " + " | ".join(seed_cell(rs.get(k, {})) for k in sets) + " |")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="*", default=None,
                   help=f"MoE rows of the experiment table (run folders exp<row>_moe_s<seed>; default "
                        f"{' '.join(DEFAULT_ROWS)} unless --run is given)")
    p.add_argument("--seed", type=int, nargs="+", default=[0],
                   help="which seed's run of each row; with several, also how alike the seeds' routing is")
    p.add_argument("--run", action="append", default=[], help="a run folder (repeat for more)")
    p.add_argument("--checkpoint", default="best.pt", choices=["best.pt", "model.pt"])
    p.add_argument("--limit", type=int, default=0, help="at most this many photos per set (0 = all)")
    p.add_argument("--img-size", type=int, default=None, help="default: the run's own")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--classes", default="all", choices=["all", "55"],
                   help="55: only photos of the 55 VizWiz classes (row unseen); written to expert_check_55/")
    p.add_argument("--vizwiz", action="store_true",
                   help="also the real VizWiz photos, routing only (their flaw: the quality flags)")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    args = p.parse_args(argv)

    rows = args.rows if args.rows is not None else ([] if args.run else DEFAULT_ROWS)
    by_row = {r: [runs_dir() / f"exp{r}_moe_s{s}" for s in args.seed] for r in rows}
    folders = [f for fs in by_row.values() for f in fs] + [Path(r) for r in args.run]
    missing = [f for f in folders if not (f / args.checkpoint).exists()]
    if missing:
        print("No " + args.checkpoint + " in: " + ", ".join(str(f) for f in missing), file=sys.stderr)
        folders = [f for f in folders if f not in missing]
        if not folders:
            return 1
    device = pick_device(args.device)
    done = {f: run_one(f, args, device) for f in folders}
    for fs in by_row.values():
        seeds = [f for f in fs if f in done]
        if len(seeds) < 2:
            continue
        agree = seed_agreement({f.name: done[f][1] for f in seeds})
        for f in seeds:
            summary = done[f][0]
            summary["seed_agreement"] = agree
            write(f, summary, show=False)
        print("\n".join(seed_markdown(agree)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
