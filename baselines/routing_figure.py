"""Routing + Grad-CAM figure: clean-mode models only, inference only (no training).

    python -m baselines.routing_figure                       # 20d s0, 1a, 14a s0 (best.pt); all photos
    python -m baselines.routing_figure --limit 200           # a quick look: 200 VizWiz / ES photos
    python -m baselines.routing_figure --repick              # choose the Grad-CAM photos again (seed --seed)

Models (nothing from 2d / 3d / 4d or any other mixed-mode run, nor earlier expert_check / gradcam outputs):
    20d s0   the MoE trained on clean Tiny + ES + the 90k hand-coded copies (exp20d_moe_s0/best.pt)
    1a       the pretrained ResNet-50 (ImageNet weights, the 200 Tiny scores kept: baselines.test.PretrainedTo200)
    14a s0   ResNet-50 fine-tuned on clean Tiny + ES (exp14a_resnet50_s0/best.pt)
Photos as the test sees them (resized to the run's size, ImageNet normalisation); the MoE without camera settings
(f = 0), as at test time.

Writes <data root>/runs/baselines/figure_routing_gradcam/ (--out):
1. Routing, 20d s0 on every VizWiz test photo (2,397) and every ES-test auto-exposure photo:
    routing_by_condition.csv  per condition (all VizWiz; none, blur, dark, bright, framing, rotation, obstruction;
                              ES auto-exposure): n, % of photos whose top-1 expert is e0..e3, and the mean gate
                              weight of each expert (the top-2 blend the MoE uses: 0 for the two left out). A photo
                              with several flags counts in each of its conditions; photos without flags ("unknown")
                              and "other" (OTH) only in "all VizWiz".
    routing_nmi.json          NMI between top-1 expert and VizWiz flag, on single-flag photos only (and "none"), with
                              the NMI of 1,000 shuffles of the flags (mean, 95th percentile, p) and the counts table
                              (expert_check.routing_info)
    expert_load_by_epoch.csv  each expert's share of the top-2 slots per training epoch (history.json routing)
2. expert_accuracy_vizwiz.csv  on the same VizWiz photos, guesses limited to the 55 shared classes and right if any of
                              the photo's labels (as baselines.test): the MoE, each expert forced alone (its own
                              layer4 + fc on the shared trunk), "any expert correct", and 1a and 14a s0 for
                              reference; overall and per condition (first row: n)
3. Grad-CAM, one VizWiz photo per condition (exactly one flag; seeded; bright and obstruction only if there are any):
    gradcam_photos.txt        the chosen photos (condition, file name): every model uses these; kept across reruns
                              (--repick to choose again)
    gradcam_<flag>.png        photo | 1a | 14a | e0 | e1 | e2 | e3, each with its prediction (55 classes, ✓/✗);
                              the experts with the router's gate weight
    gradcam_grid.png          all the photos, one row each
    gradcam_summary.json      per photo: each model's prediction and whether it is right, the router's weights and
                              probabilities, and the Pearson correlation between maps (e0 vs 14a, e0 vs e1 / e2 / e3,
                              1a vs 14a)
    Maps: Grad-CAM (gradcam._cam) on the last block of layer4, 7 x 7 at 224 px: 1a and 14a their layer4[-1]; each
    expert its own layer4[-1], its own logit (gradcam.moe_cams). Target: the photo's true label (the first shared one).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from camawaremoe.utils.device import pick_device

from .common import runs_dir
from .data import ESIndexed, VizWizCls, collate, es_rows, make_transform, vizwiz_rows
from .expert_check import routing_info
from .gradcam import _cam, moe_cams
from .models import build_model
from .moe import EXPERT_NAMES

MOE_RUN, RESNET_RUN = "exp20d_moe_s0", "exp14a_resnet50_s0"
# condition -> VizWiz flag code, in the order of the table
CONDITIONS = {"none": "none", "blur": "BLR", "dark": "DRK", "bright": "BRT", "framing": "FRM", "rotation": "ROT",
              "obstruction": "OBS"}
GRADCAM_ORDER = ["none", "blur", "dark", "framing", "rotation", "bright", "obstruction"]
ES_AUTO = "ES auto-exposure"
SHUFFLES = 1000
COLUMNS = ["photo", "1a", "14a", *EXPERT_NAMES]


# --------------------------------------------------------------------------
# Models and photos
# --------------------------------------------------------------------------
def load_run(folder, checkpoint):
    path = Path(folder) / checkpoint
    if not path.exists():
        raise SystemExit(f"{path} not found")
    ck = torch.load(path, map_location="cpu")
    model = build_model(ck["model"], pretrained=False, **ck.get("model_kwargs", {}))
    model.load_state_dict(ck["state_dict"])
    cfg = ck.get("config", {})
    if cfg.get("mode", "clean") != "clean":
        raise SystemExit(f"{path}: trained with mode {cfg.get('mode')!r}, not clean: this figure uses clean-mode "
                         "models only")
    return model.eval(), cfg


def pretrained_1a(download=True):
    from .test import PretrainedTo200
    return PretrainedTo200(download, "resnet50").eval()


def conditions_of(flags):
    """The table's conditions a photo's flags put it in ([] for "unknown")."""
    codes = flags.split("|")
    return [c for c, code in CONDITIONS.items() if code in codes]


def single_condition(flags):
    """The condition of a photo with exactly one flag (or none), else None."""
    c = conditions_of(flags)
    return c[0] if len(c) == 1 and "|" not in flags else None


def class_names():
    """Tiny id -> a short readable name (torchvision's ImageNet category)."""
    from torchvision.models import ResNet50_Weights

    from .classes import TINY_IN_1K
    cats = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    return [cats[i] for i in TINY_IN_1K]


def limited_pred(logits, shared):
    """argmax over the shared classes only: (B, C) -> (B,) Tiny ids."""
    return shared[logits[:, shared].argmax(1)]


def right(pred, labels):
    return [int(p) in set(map(int, lab.split("|"))) for p, lab in zip(pred.tolist(), labels, strict=True)]


# --------------------------------------------------------------------------
# 1 + 2: routing and accuracy over whole sets
# --------------------------------------------------------------------------
@torch.no_grad()
def moe_pass(model, loader, device, shared=None, others=()):
    """Per photo: top-1 expert, gate weights, flags, and (shared given) whether the MoE / each expert / each of
    others is right."""
    out = {"top1": [], "weights": [], "flags": [], "right": {}}
    for x, _, info in loader:
        x = x.to(device)
        h = model.trunk(x)
        res = model.head(h)
        out["top1"].append(res["probs"].argmax(1).cpu())
        out["weights"].append(res["weights"].cpu())
        out["flags"] += info.get("flags", [""] * len(x))
        if shared is None:
            continue
        preds = {"MoE": limited_pred(res["logits"], shared)}
        for name, e in zip(EXPERT_NAMES, model.experts, strict=True):
            preds[name] = limited_pred(e(h), shared)
        for name, m in others:
            preds[name] = limited_pred(m(x), shared)
        for name, p in preds.items():
            out["right"].setdefault(name, []).extend(right(p.cpu(), info["labels"]))
    out["top1"] = torch.cat(out["top1"]).numpy()
    out["weights"] = torch.cat(out["weights"]).numpy()
    out["right"] = {k: np.array(v) for k, v in out["right"].items()}
    return out


def routing_row(name, top1, weights):
    n = len(top1)
    row = {"condition": name, "n": n}
    for k, e in enumerate(EXPERT_NAMES):
        row[f"top1_{e}_pct"] = round(100 * float((top1 == k).mean()), 2) if n else None
    for k, e in enumerate(EXPERT_NAMES):
        row[f"mean_gate_{e}"] = round(float(weights[:, k].mean()), 4) if n else None
    return row


def routing_table(viz, es):
    rows = [routing_row("all VizWiz", viz["top1"], viz["weights"])]
    for c in CONDITIONS:
        keep = np.array([c in conditions_of(f) for f in viz["flags"]], dtype=bool)
        rows.append(routing_row(c, viz["top1"][keep], viz["weights"][keep]))
    rows.append(routing_row(ES_AUTO, es["top1"], es["weights"]))
    return rows


def routing_nmi(viz, shuffles=SHUFFLES, seed=0):
    single = [single_condition(f) for f in viz["flags"]]
    keep = np.array([s is not None for s in single], dtype=bool)
    info = routing_info(viz["top1"][keep], np.array(single, dtype=object)[keep], shuffles=shuffles, seed=seed)
    return {"what": "NMI between 20d s0's top-1 expert and the VizWiz quality flag, single-flag photos (and 'none') "
                    "only; shuffled = the same photos with the flags shuffled (chance on a set this size)",
            "photos": int(keep.sum()), "left_out": int((~keep).sum()),
            "per_flag": {c: int(sum(s == c for s in single)) for c in CONDITIONS}, **info}


def accuracy_table(viz):
    flags = viz["flags"]
    groups = {"all": np.ones(len(flags), dtype=bool)}
    for c in CONDITIONS:
        groups[c] = np.array([c in conditions_of(f) for f in flags], dtype=bool)
    r = viz["right"]
    models = {"MoE": r["MoE"], **{e: r[e] for e in EXPERT_NAMES},
              "any expert correct": np.any([r[e] for e in EXPERT_NAMES], axis=0)}
    models.update({k: v for k, v in r.items() if k not in models})
    rows = [{"model": "n", **{g: int(m.sum()) for g, m in groups.items()}}]
    for name, ok in models.items():
        rows.append({"model": name, **{g: round(100 * float(ok[m].mean()), 2) if m.any() else None
                                       for g, m in groups.items()}})
    return rows


def expert_load(folder):
    path = Path(folder) / "history.json"
    if not path.exists():
        return []
    return [{"epoch": h["epoch"], **h["routing"]["expert_load"]} for h in json.loads(path.read_text())
            if "routing" in h]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# 3: Grad-CAM
# --------------------------------------------------------------------------
def pick_photos(rows, seed):
    """{condition: row}: one photo per condition with exactly that one flag, chosen with a fixed seed."""
    rng = np.random.default_rng(seed)
    picks = {}
    for c in GRADCAM_ORDER:
        cand = sorted((r for r in rows if single_condition(r["flags"]) == c), key=lambda r: r["name"])
        if cand:
            picks[c] = cand[int(rng.integers(len(cand)))]
    return picks


def chosen_photos(rows, path, seed, repick):
    """The photos of gradcam_photos.txt if it is there (and not repick), else a new pick written to it."""
    by_name = {r["name"]: r for r in rows}
    if path.exists() and not repick:
        picks = {}
        for line in path.read_text().splitlines():
            if line and not line.startswith("#"):
                c, name = line.split("\t")[:2]
                if name not in by_name:
                    raise SystemExit(f"{path}: {name} is not a VizWiz test photo (--repick to choose again)")
                picks[c] = by_name[name]
        return picks
    picks = pick_photos(rows, seed)
    path.write_text("# condition\tfile name\tlabels (Tiny ids)\tflags\n" + "".join(
        f"{c}\t{r['name']}\t{';'.join(map(str, r['labels']))}\t{r['flags']}\n" for c, r in picks.items()))
    return picks


def resnet_cams(net, x, target, keep=None):
    """Grad-CAM on net.layer4[-1] (a torchvision ResNet) for target (B,): ((B, h, w) maps, (B, C) logits)."""
    acts = {}
    hook = net.layer4[-1].register_forward_hook(lambda _m, _i, o: acts.__setitem__("a", o))
    try:
        with torch.enable_grad():
            logits = net(x)
            logits = logits[:, keep] if keep is not None else logits
            rows = torch.arange(len(x), device=x.device)
            g, = torch.autograd.grad(logits[rows, target].sum(), acts["a"])
    finally:
        hook.remove()
    return _cam(acts["a"].detach(), g), logits.detach()


def pearson(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    d = float(a.norm() * b.norm())
    return round(float((a * b).sum()) / d, 4) if d > 0 else None   # a flat map: no correlation


def gradcam_all(moe, r1a, r14a, picks, tf, device, shared, names):
    """Maps, predictions and the summary for the chosen photos. Returns (summary, [(cond, image, maps, titles)])."""
    from PIL import Image

    from .data import collate as _collate
    conds = list(picks)
    ds = VizWizCls([picks[c] for c in conds], tf)
    x, _, info = _collate([ds[i] for i in range(len(ds))])
    x = x.to(device)
    target = torch.tensor([picks[c]["labels"][0] for c in conds], device=device)

    moe_res = moe_cams(moe, x, target)
    cam_1a, log_1a = resnet_cams(r1a.net, x, target, r1a.keep)
    cam_14a, log_14a = resnet_cams(r14a, x, target)
    with torch.no_grad():
        h = moe.trunk(x)
        out = moe.head(h)
        preds = {"1a": limited_pred(log_1a, shared), "14a": limited_pred(log_14a, shared),
                 "MoE": limited_pred(out["logits"], shared)}
        for name, e in zip(EXPERT_NAMES, moe.experts, strict=True):
            preds[name] = limited_pred(e(h), shared)
    maps = {"1a": cam_1a, "14a": cam_14a, **{e: moe_res["expert"][:, k] for k, e in enumerate(EXPERT_NAMES)}}

    summary, panels = [], []
    for i, c in enumerate(conds):
        r = picks[c]
        labels = info["labels"][i]
        ok = {m: right(p[i:i + 1].cpu(), [labels])[0] for m, p in preds.items()}
        w = {e: round(float(moe_res["weights"][i, k]), 4) for k, e in enumerate(EXPERT_NAMES)}
        models = {m: {"pred": int(preds[m][i]), "pred_name": names[int(preds[m][i])], "correct": ok[m],
                      **({"gate_weight": w[m], "router_prob": round(float(moe_res["probs"][i, k]), 4)}
                         if m in EXPERT_NAMES else {})}
                  for k, m in [(None, "1a"), (None, "14a"), (None, "MoE"), *enumerate(EXPERT_NAMES)]}
        summary.append({
            "condition": c, "file": r["name"], "flags": r["flags"], "labels": r["labels"],
            "label_names": [names[t] for t in r["labels"]], "target": int(target[i]),
            "target_name": names[int(target[i])], "models": models, "router_weights": w,
            "router_top1": EXPERT_NAMES[int(moe_res["probs"][i].argmax())],
            "map_correlation": {
                "e0_vs_14a": pearson(maps["e0"][i], maps["14a"][i]),
                **{f"e0_vs_{e}": pearson(maps["e0"][i], maps[e][i]) for e in EXPERT_NAMES[1:]},
                "1a_vs_14a": pearson(maps["1a"][i], maps["14a"][i])}})
        img = Image.open(r["path"]).convert("RGB").resize(tuple(x.shape[-2:][::-1]))
        titles = {"photo": f"{c}\ntrue: {' / '.join(names[t] for t in r['labels'])}"}   # right if any of them
        for m in COLUMNS[1:]:
            mark = "✓" if ok[m] else "✗"
            top = f"{m}  w={w[m]:.2f}" if m in EXPERT_NAMES else m
            titles[m] = f"{top}\n{names[int(preds[m][i])]} {mark}"
        panels.append((c, img, {m: maps[m][i].detach().cpu() for m in maps}, titles,
                       {m: ok[m] for m in COLUMNS[1:]}))
    return summary, panels


def draw(panels, path, tile=2.2):
    """One row per photo: photo | 1a | 14a | e0..e3, each map over the photo (jet, scaled to [0, 1] on its own)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn.functional as F

    fig, axes = plt.subplots(len(panels), len(COLUMNS), figsize=(tile * len(COLUMNS), tile * 1.2 * len(panels)),
                             squeeze=False)
    for row, (_c, img, maps, titles, ok) in zip(axes, panels, strict=True):
        arr = np.asarray(img)
        for ax, col in zip(row, COLUMNS, strict=True):
            ax.imshow(arr)
            if col != "photo":
                m = F.interpolate(maps[col][None, None].float(), size=arr.shape[:2], mode="bilinear",
                                  align_corners=False)[0, 0]
                m = (m - m.min()) / (m.max() - m.min()).clamp_min(1e-8)
                ax.imshow(m.numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.set_title(titles[col], fontsize=8, color="black" if col == "photo" else
                         ("#1a7f37" if ok[col] else "#b42318"))
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--moe-run", help=f"default <runs>/{MOE_RUN}")
    p.add_argument("--resnet-run", help=f"default <runs>/{RESNET_RUN}")
    p.add_argument("--checkpoint", default="best.pt", choices=["best.pt", "model.pt"])
    p.add_argument("--out", help="default <runs>/figure_routing_gradcam")
    p.add_argument("--limit", type=int, default=0, help="at most this many VizWiz / ES photos (0 = all)")
    p.add_argument("--shuffles", type=int, default=SHUFFLES)
    p.add_argument("--seed", type=int, default=0, help="the Grad-CAM photo pick and the shuffles")
    p.add_argument("--repick", action="store_true", help="choose the Grad-CAM photos again")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--no-download", action="store_true", help=argparse.SUPPRESS)  # tests: 1a with random weights
    args = p.parse_args(argv)

    runs = runs_dir()
    moe_dir = Path(args.moe_run) if args.moe_run else runs / MOE_RUN
    res_dir = Path(args.resnet_run) if args.resnet_run else runs / RESNET_RUN
    out = Path(args.out) if args.out else runs / "figure_routing_gradcam"
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    moe, cfg = load_run(moe_dir, args.checkpoint)
    if not hasattr(moe, "experts"):
        raise SystemExit(f"{moe_dir} is not an MoE run")
    r14a, _ = load_run(res_dir, args.checkpoint)
    r1a = pretrained_1a(not args.no_download)
    for m in (moe, r14a, r1a):
        m.to(device)
    tf = make_transform(cfg.get("img_size", 224))
    rows, shared = vizwiz_rows(args.index)
    shared_t = torch.tensor(shared, device=device)
    names = class_names()
    print(f"20d: {moe_dir / args.checkpoint}\n14a: {res_dir / args.checkpoint}\n1a: ImageNet ResNet-50\n"
          f"VizWiz: {len(rows)} photos, {len(shared)} shared classes; out: {out}", flush=True)

    # 1 + 2
    viz_rows = rows[:args.limit] if args.limit else rows
    es = es_rows("test", "auto", args.index)
    es = es.iloc[:args.limit] if args.limit else es
    kw = {"batch_size": args.batch_size, "num_workers": args.workers, "collate_fn": collate}
    viz = moe_pass(moe, DataLoader(VizWizCls(viz_rows, tf), **kw), device, shared_t,
                   others=[("1a", r1a), ("14a s0", r14a)])
    es_out = moe_pass(moe, DataLoader(ESIndexed(es, tf), **kw), device)
    routing = routing_table(viz, es_out)
    write_csv(out / "routing_by_condition.csv", routing)
    nmi = routing_nmi(viz, args.shuffles, args.seed)
    (out / "routing_nmi.json").write_text(json.dumps(nmi, indent=2) + "\n")
    load = expert_load(moe_dir)
    if load:
        write_csv(out / "expert_load_by_epoch.csv", load)
    else:
        print(f"no routing in {moe_dir / 'history.json'}: expert_load_by_epoch.csv not written", flush=True)
    acc = accuracy_table(viz)
    write_csv(out / "expert_accuracy_vizwiz.csv", acc)

    # 3
    picks = chosen_photos(rows, out / "gradcam_photos.txt", args.seed, args.repick)
    summary, panels = gradcam_all(moe, r1a, r14a, picks, tf, device, shared_t, names)
    for panel in panels:
        draw([panel], out / f"gradcam_{panel[0]}.png")
    draw(panels, out / "gradcam_grid.png")
    (out / "gradcam_summary.json").write_text(json.dumps(
        {"models": {"20d": str(moe_dir / args.checkpoint), "14a": str(res_dir / args.checkpoint),
                    "1a": "ImageNet ResNet-50 (PretrainedTo200)"},
         "target": "the photo's true label (its first shared one); predictions limited to the 55 shared classes",
         "maps": "Grad-CAM on the last block of layer4 (each expert its own); correlation = Pearson over the 7 x 7 "
                 "maps",
         "photos": summary}, indent=2, ensure_ascii=False) + "\n")

    # report
    print("\nRouting (20d s0): % top-1 per expert | mean gate weight")
    for r in routing:
        top = " ".join(f"{r[f'top1_{e}_pct']:5.1f}" if r["n"] else "  n/a" for e in EXPERT_NAMES)
        gate = " ".join(f"{r[f'mean_gate_{e}']:.3f}" if r["n"] else "  n/a" for e in EXPERT_NAMES)
        print(f"  {r['condition']:<18} n={r['n']:<5} {top} | {gate}")
    if nmi.get("n"):
        s = nmi["shuffled"]
        print(f"\nNMI(top-1 expert, flag) = {nmi['nmi']:.4f} on {nmi['n']} single-flag photos; shuffled mean "
              f"{s['mean']:.4f}, 95th pct {s['p95']:.4f}, p = {s['p']}")
    print("\nVizWiz accuracy, 55 classes (%):")
    for r in acc[1:]:
        print(f"  {r['model']:<20} all {r['all']}")
    print(f"\nGrad-CAM photos: {', '.join(f'{c} {r['name']}' for c, r in picks.items())}")
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
