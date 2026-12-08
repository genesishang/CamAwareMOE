"""Grad-CAM for the MoE: where each expert looks, and what in the photo makes the router pick it.

    python -m baselines.gradcam                                  # rows 2d, 3d, 4d, seed 0 (best.pt)
    python -m baselines.gradcam --rows 20d 21d 22d --seed 1      # any MoE rows of the table
    python -m baselines.gradcam --run <run folder> --run <...>   # or any run folders
    python -m baselines.gradcam --per-flaw 5 --target pred       # more photos; explain the prediction instead

Two kinds of map per photo (Selvaraju et al. 2017, Grad-CAM: ReLU(sum_c mean(dS/dA_c) * A_c)):
    expert ek    A = expert k's own layer4 output (7 x 7 at 224 px), S = expert k's logit for the target class
                 (the true class, or with --target pred the MoE's predicted class, the same for every expert).
                 All 4 experts are run, also the 2 the router left out, so the maps can be compared.
    router -> ek A = the shared trunk's layer3 output (14 x 14), S = log p_k, the router's log probability of
                 expert k (a softmax, so this shows what favours k over the other three). Settings are never
                 given (f = 0), as at test time. Not drawn for gates="fixed" (row 8, no router).

The photos are the same for every run, so runs can be compared tile by tile: --per-flaw Tiny held-out (role=tune)
images, each shown clean, with each of the six flaws (the default flaw model, as in training) and with a simulated
camera setting, plus --per-flaw ES-tune photos per capture (manual, auto). Validation data only: the test sets
are never used.

Writes into each run folder, gradcam/:
    <group>.png   one row per photo: the photo, router -> e0..e3, e0..e3. A router tile is marked * when that
                  expert is in the top 2; an expert tile shows its gate weight and whether it alone gets the
                  class right (ok / x).
    summary.json  per group: the router's mean probabilities, each expert's accuracy on its own, and how alike
                  the experts' maps are (mean Pearson correlation over the 6 expert pairs, per photo, then
                  averaged; near 1 = they look at the same places, and differ only in which photos they get).
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from camawaremoe.utils.device import pick_device

from .augment import FLAWS, apply_flaw, random_camera
from .common import runs_dir
from .data import es_rows, make_transform, tiny_from_index
from .models import build_model
from .moe import EXPERT_NAMES, N_EXPERTS

DEFAULT_ROWS = ["2d", "3d", "4d"]
GROUPS = ["clean", *FLAWS, "camera", "es_manual", "es_auto"]


# --------------------------------------------------------------------------
# The maps
# --------------------------------------------------------------------------
def _cam(acts, grads):
    """Grad-CAM from activations and gradients (B, C, H, W): (B, H, W), not yet scaled."""
    return F.relu((grads.mean((2, 3), keepdim=True) * acts).sum(1))


def moe_cams(model, x, target=None):
    """Grad-CAM maps for a batch. target: (B,) class per photo, or None for the MoE's prediction.

    Returns {expert: (B, K, h4, w4), router: (B, K, h3, w3) or None, probs, weights: (B, K),
    expert_pred: (B, K), pred: (B,), target: (B,)}; maps not scaled (scale with normalise)."""
    model.eval()
    with torch.no_grad():
        h0 = model.trunk(x)
        out = model.head(h0)
    target = out["logits"].argmax(1) if target is None else target.to(x.device)
    rows = torch.arange(len(x), device=x.device)

    expert_maps, expert_pred = [], []
    for e in model.experts:
        h = h0.detach()
        with torch.enable_grad():
            a = e.layer4(h)
            logits = e.fc(torch.flatten(F.adaptive_avg_pool2d(a, 1), 1))
            g, = torch.autograd.grad(logits[rows, target].sum(), a)
        expert_maps.append(_cam(a.detach(), g))
        expert_pred.append(logits.detach().argmax(1))

    router_maps = None
    if model.gates != "fixed":
        router_maps = []
        b = len(x)
        emb = model.embed(torch.full((b, 3), float("nan"), device=x.device), torch.zeros(b, device=x.device))
        for k in range(N_EXPERTS):
            with torch.enable_grad():
                h = h0.detach().requires_grad_(True)
                logp = F.log_softmax(model.router(torch.cat([h.mean((2, 3)), emb.detach()], 1)), 1)
                g, = torch.autograd.grad(logp[:, k].sum(), h)
            router_maps.append(_cam(h.detach(), g))
        router_maps = torch.stack(router_maps, 1)

    return {"expert": torch.stack(expert_maps, 1), "router": router_maps, "probs": out["probs"],
            "weights": out["weights"], "expert_pred": torch.stack(expert_pred, 1),
            "pred": out["logits"].argmax(1), "target": target}


def normalise(maps):
    """Scale each map to [0, 1] on its own (an all-zero map stays 0)."""
    flat = maps.flatten(-2)
    lo, hi = flat.min(-1, keepdim=True).values, flat.max(-1, keepdim=True).values
    return ((flat - lo) / (hi - lo).clamp_min(1e-8)).view_as(maps)


def map_similarity(maps):
    """Mean Pearson correlation over the pairs of maps, per photo: (B, K, h, w) -> (B,), NaN where a map is flat."""
    flat = maps.flatten(2).float()
    flat = flat - flat.mean(-1, keepdim=True)
    flat = flat / flat.norm(dim=-1, keepdim=True)        # a flat map gives NaN, left out of the means
    pairs = [(flat[:, i] * flat[:, j]).sum(-1) for i, j in itertools.combinations(range(maps.shape[1]), 2)]
    return torch.stack(pairs, 1).mean(1)


# --------------------------------------------------------------------------
# The photos (the same for every run)
# --------------------------------------------------------------------------
def pick_photos(per_flaw, seed=0, index=None):
    """[(group, PIL image, label, name)]: per_flaw Tiny held-out images x (clean, six flaws, camera), then
    per_flaw ES-tune photos per capture."""
    _, hold = tiny_from_index(index)
    rng = np.random.default_rng(seed)
    picks = [hold[i] for i in rng.choice(len(hold), size=min(per_flaw, len(hold)), replace=False)]
    photos = []
    for n, (path, label) in enumerate(picks):
        base = Image.open(path).convert("RGB")
        photos.append(("clean", base, label, Path(path).name))
        for f, flaw in enumerate(FLAWS):
            img = apply_flaw(base.copy(), flaw, np.random.default_rng([seed, n, f]))
            photos.append((flaw, img, label, Path(path).name))
        img, s = random_camera(base.copy(), np.random.default_rng([seed, n, 99]))
        photos.append(("camera", img, label,
                       f"{Path(path).name} ISO{s['iso']:.0f} {s['shutter']:.3g}s f{s['aperture']:.0f}"))
    for capture in ("manual", "auto"):
        rows = es_rows("tune", capture, index)
        for r in rows.sample(n=min(per_flaw, len(rows)), random_state=seed).itertuples():
            photos.append((f"es_{capture}", Image.open(r.path).convert("RGB"), int(r.label),
                           f"{Path(r.path).name} {r.light} p{int(r.param_k)}"))
    return photos


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def overlay(img, cam, size):
    """The photo at size x size with the map (2-D, in [0, 1]) on top in the jet colours."""
    from matplotlib import colormaps
    base = np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255
    up = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
                    dtype=np.float32) / 255
    heat = colormaps["jet"](up)[..., :3]
    return Image.fromarray((np.clip(0.55 * base + 0.45 * heat, 0, 1) * 255).astype(np.uint8))


def caption(tile, text):
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, tile.width, 12], fill=(0, 0, 0))
    d.text((2, 0), text, fill=(255, 255, 255))
    return tile


def draw_group(rows, size):
    """rows: [(photo, name, label, result index i, res)] -> one PNG."""
    n_cols = 1 + 2 * N_EXPERTS
    sheet = Image.new("RGB", (n_cols * size, len(rows) * (size + 14)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, (img, name, label, i, res) in enumerate(rows):
        y = r * (size + 14)
        d.text((2, y), f"{name}  class {label}, MoE says {int(res['pred'][i])}", fill=(0, 0, 0))
        y += 14
        tiles = [caption(img.convert("RGB").resize((size, size), Image.BICUBIC), "photo")]
        for k, ename in enumerate(EXPERT_NAMES):
            if res["router"] is None:
                tiles.append(caption(Image.new("RGB", (size, size), (220, 220, 220)), f"no router ({ename})"))
            else:
                top = "*" if res["weights"][i, k] > 0 else ""
                tiles.append(caption(overlay(img, res["router"][i, k].numpy(), size),
                                     f"router>{ename}{top} p={res['probs'][i, k]:.2f}"))
        for k, ename in enumerate(EXPERT_NAMES):
            ok = "ok" if int(res["expert_pred"][i, k]) == label else "x"
            tiles.append(caption(overlay(img, res["expert"][i, k].numpy(), size),
                                 f"{ename} w={res['weights'][i, k]:.2f} {ok}"))
        for c, t in enumerate(tiles):
            sheet.paste(t, (c * size, y))
    return sheet


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
def load_moe(folder, which="best.pt"):
    ckpt = torch.load(Path(folder) / which, map_location="cpu")
    if ckpt["model"] != "moe":
        raise SystemExit(f"{folder}: a {ckpt['model']}, not the MoE")
    model = build_model("moe", pretrained=False, **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt.get("config", {})


def run_one(folder, photos, args, device):
    model, cfg = load_moe(folder, args.checkpoint)
    model.to(device)
    tf = make_transform(args.img_size or cfg.get("img_size", 224))
    results = []                                     # per photo: (i, res) of its batch
    for start in range(0, len(photos), args.batch_size):
        chunk = photos[start:start + args.batch_size]
        x = torch.stack([tf(p[1]) for p in chunk]).to(device)
        labels = torch.tensor([p[2] for p in chunk])
        res = moe_cams(model, x, labels if args.target == "true" else None)
        res = {k: (v.detach().float().cpu() if v is not None else None) for k, v in res.items()}
        res["sim_expert"] = map_similarity(res["expert"])
        res["sim_router"] = map_similarity(res["router"]) if res["router"] is not None else None
        res["expert"] = normalise(res["expert"])
        res["router"] = normalise(res["router"]) if res["router"] is not None else None
        results += [(i, res) for i in range(len(chunk))]

    out = Path(folder) / "gradcam"
    out.mkdir(exist_ok=True)
    summary = {"run": Path(folder).name, "checkpoint": args.checkpoint, "target": args.target,
               "gates": model.gates, "groups": {}}
    for group in GROUPS:
        members = [(p, r) for p, r in zip(photos, results, strict=True) if p[0] == group]
        if not members:
            continue
        draw_group([(p[1], p[3], p[2], i, res) for p, (i, res) in members], args.tile).save(out / f"{group}.png")

        def mean(key, j=None, members=members):
            vals = [r[key][i] if j is None else r[key][i, j] for _, (i, r) in members if r[key] is not None]
            vals = [float(v) for v in vals if not np.isnan(float(v))]
            return round(sum(vals) / len(vals), 4) if vals else None

        summary["groups"][group] = {
            "n": len(members),
            "moe_accuracy": round(np.mean([int(r["pred"][i]) == p[2] for p, (i, r) in members]), 4),
            "router_probs": {e: mean("probs", k) for k, e in enumerate(EXPERT_NAMES)},
            "in_top2": {e: round(np.mean([float(r["weights"][i, k] > 0) for _, (i, r) in members]), 4)
                        for k, e in enumerate(EXPERT_NAMES)},
            "expert_accuracy": {e: round(np.mean([int(r["expert_pred"][i, k]) == p[2] for p, (i, r) in members]),
                                         4) for k, e in enumerate(EXPERT_NAMES)},
            "expert_map_similarity": mean("sim_expert"),
            "router_map_similarity": mean("sim_router"),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{Path(folder).name}: {len(photos)} photos -> {out}", flush=True)
    for g, s in summary["groups"].items():
        print(f"  {g:10s} expert maps alike {s['expert_map_similarity']}  router "
              + " ".join(f"{e}={p}" for e, p in s["router_probs"].items()), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="*", default=None,
                   help=f"MoE rows of the experiment table (run folders exp<row>_moe_s<seed>; default "
                        f"{' '.join(DEFAULT_ROWS)} unless --run is given)")
    p.add_argument("--seed", type=int, default=0, help="which seed's run of each row")
    p.add_argument("--run", action="append", default=[], help="a run folder (repeat for more)")
    p.add_argument("--checkpoint", default="best.pt", choices=["best.pt", "model.pt"])
    p.add_argument("--target", default="true", choices=["true", "pred"],
                   help="explain the true class, or the MoE's prediction")
    p.add_argument("--per-flaw", type=int, default=3, help="Tiny images per flaw, and ES photos per capture")
    p.add_argument("--photo-seed", type=int, default=0, help="which photos (the same for every run)")
    p.add_argument("--img-size", type=int, default=None, help="default: the run's own")
    p.add_argument("--tile", type=int, default=160, help="tile size in pixels")
    p.add_argument("--batch-size", type=int, default=32)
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
    photos = pick_photos(args.per_flaw, args.photo_seed, args.index)
    for f in folders:
        run_one(f, photos, args, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
