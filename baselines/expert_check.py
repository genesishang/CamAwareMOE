"""Did the MoE's experts learn? Each expert on its own, and how far each moved from where it started.

    python -m baselines.expert_check                                 # rows 2d, 3d, 4d, seed 0 (best.pt)
    python -m baselines.expert_check --rows 20d 21d 22d --seed 1     # any MoE rows of the table
    python -m baselines.expert_check --run <run folder> --run <...>  # or any run folders
    python -m baselines.expert_check --limit 500                     # a quick look: 500 photos per set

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

Writes into each run folder, expert_check/: summary.json and summary.md.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from camawaremoe.utils.device import pick_device

from .common import runs_dir
from .data import ESIndexed, TinyAugmented, collate, es_tune_sample, make_transform, tiny_from_index
from .gradcam import DEFAULT_ROWS
from .models import build_model
from .moe import EXPERT_NAMES, N_EXPERTS

CHANCE = 100 / 200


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
    """Run every batch; returns {"all": scores, <group>: scores} (groups from info[group_key], if given)."""
    model.eval()
    parts = {"label": [], "expert_pred": [], "pred": [], "probs": [], "weights": [], "group": []}
    for images, labels, info in loader:
        res = expert_outputs(model, images.to(device))
        parts["label"].append(labels)
        for k in ("expert_pred", "pred", "probs", "weights"):
            parts[k].append(res[k].float().cpu())
        parts["group"] += info[group_key] if group_key else [None] * len(labels)
    cat = {k: torch.cat(v) for k, v in parts.items() if k != "group"}
    groups = parts["group"]
    out = {"all": scores(cat, torch.ones(len(groups), dtype=torch.bool))}
    for g in sorted({g for g in groups if g is not None}):
        out[g] = scores(cat, torch.tensor([x == g for x in groups]))
    return out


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
def loaders(args, img_size):
    """The validation sets: {name: (loader, group key)}."""
    tf = make_transform(img_size)
    _, hold = tiny_from_index(args.index)
    tune = es_tune_sample(index=args.index)
    if args.limit:
        hold = hold[:: max(1, len(hold) // args.limit)][: args.limit]
        tune = tune.sample(n=min(args.limit, len(tune)), random_state=0)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    return {"holdout_clean": (DataLoader(TinyAugmented(hold, "clean", tf), **kw), None),
            "holdout_damaged": (DataLoader(TinyAugmented(hold, "mixed", tf, p_clean=0.0, fixed=True, seed=123),
                                           **kw), "flaw"),
            "es_tune": (DataLoader(ESIndexed(tune, tf), **kw), "capture")}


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
               "chance_accuracy": CHANCE, "sets": {}}

    for name, (loader, key) in loaders(args, args.img_size or cfg.get("img_size", 224)).items():
        summary["sets"][name] = score_set(model, loader, device, key)

    if cfg.get("no_pretrained"):
        summary["drift"] = None
        summary["drift_note"] = "trained --no-pretrained: the starting weights can't be rebuilt"
    else:
        start = build_model("moe", pretrained=True, **ckpt_kwargs).to(device)
        summary["drift"] = drift(model, start)
    summary["heads"] = heads(model)

    out = Path(folder) / "expert_check"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(summary)
    (out / "summary.md").write_text(md)
    print(md, flush=True)
    return summary


def to_markdown(s):
    lines = [f"# {s['run']} ({s['checkpoint']}, gates {s['gates']})", "",
             f"## Each expert alone (accuracy %, chance {s['chance_accuracy']}%)", "",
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
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="*", default=None,
                   help=f"MoE rows of the experiment table (run folders exp<row>_moe_s<seed>; default "
                        f"{' '.join(DEFAULT_ROWS)} unless --run is given)")
    p.add_argument("--seed", type=int, default=0, help="which seed's run of each row")
    p.add_argument("--run", action="append", default=[], help="a run folder (repeat for more)")
    p.add_argument("--checkpoint", default="best.pt", choices=["best.pt", "model.pt"])
    p.add_argument("--limit", type=int, default=0, help="at most this many photos per set (0 = all)")
    p.add_argument("--img-size", type=int, default=None, help="default: the run's own")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    args = p.parse_args(argv)

    rows = args.rows if args.rows is not None else ([] if args.run else DEFAULT_ROWS)
    folders = [runs_dir() / f"exp{r}_moe_s{args.seed}" for r in rows] + [Path(r) for r in args.run]
    missing = [f for f in folders if not (f / args.checkpoint).exists()]
    if missing:
        print("No " + args.checkpoint + " in: " + ", ".join(str(f) for f in missing), file=sys.stderr)
        folders = [f for f in folders if f not in missing]
        if not folders:
            return 1
    device = pick_device(args.device)
    for f in folders:
        run_one(f, args, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
