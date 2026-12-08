"""Fit the flaws to real VizWiz photos with the same quality labels: only photos of the fit split.

    python -m baselines.calibrate_flaws --base configs/baselines/flaw_model_v2.json     # fit, write version 3
    python -m baselines.calibrate_flaws --only obscured --dry-run                         # one fit, report only

calibrate.py fits the camera simulation to ImageNet-ES; this does the same for the flaws, against the photos they
imitate. Starting from --base, each fit tries a grid of settings, makes our version of --n Tiny ImageNet photos at
each, and keeps the one whose photos match the real ones best:
    pairs     how often a flawed photo has a second flaw, and which pairs (counted, no grid) -> p_second, pair_weights
    dark      brightness + 0.1 x log sharpness (Wasserstein)           vs photos labelled DRK
    bright    brightness + share of blown-out pixels (Wasserstein)     vs BRT
    blur      log sharpness (Wasserstein); then the motion / defocus share, grain and overall strength by
              sharpness + |CLIP "a blurry photo" mean difference|      vs BLR
    obscured  the finger's cover, brightness and saturation by |CLIP "a photo with a finger covering the lens" mean
              difference| + share of skin-hued pixels (Wasserstein)    vs OBS
--round 2 (a second try, after round 1's blur and obscured fits lost on the val split): wider blur grid (weaker
blur, more grain), and obscured scored by CLIP alone over a wider grid (bigger, brighter fingers, either palette).
--round 3 (version 4) fits the flaws that were hand-picked, scored on CLIP (ViT-B-32 openai):
    |mean CLIP probability of the flaw's prompt, ours - real| / real  +  CLIP-feature KID(ours, real) / KID(Tiny
    clean, real)  (each part 0 when ours match the real fit photos; 1 = as far as doing nothing)
    framing   shift range, zoom range, background type                 vs FRM
    rotation  share of 90/180/270 vs tilt, and the tilt range          vs ROT
    obscured  cover range, colour (palette), brightness, edge softness vs OBS
    scene     (baselines.scene) object scale, colour matching, background crop: every flaw's photos pasted into a
              scene first; the CLIP-KID part only, averaged over the six flaws vs their fit photos (the backgrounds
              are fit photos labelled with no flaw, so never compared with themselves). p_scene itself is chosen
              on the val split.
Fits run in this order and each starts from the ones before. Our photos get a second flaw as the model says (with
p_second from the pairs fit), as they will in training.

No test leakage: only rows of <data root>/baselines/index/vizwiz_flaw_split.csv with split == fit (baselines.flaw_split:
no vizwiz_test.csv photo, no near-duplicate of one, no val photo); asserted on every run. Everything is compared at
--res px (64, the Tiny ImageNet size): VizWiz photos are centre-cropped to a square and shrunk, and both sides get the
same JPEG re-encoding.

Writes --write (default configs/baselines/flaw_model.json, which baselines.augment loads) with version --version
(default 3), and under <data root>/runs/baselines/flaw_calibration/ (--out) flaw_calibration.md / .json / .png.
"""
import argparse
import io
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from .augment import FLAWS, flaw_model_dict, flawed_photo, load_flaw_model
from .common import FLAW_JSON, runs_dir

FLAG = {"dark": "DRK", "bright": "BRT", "blur": "BLR", "framing": "FRM", "rotation": "ROT", "obscured": "OBS"}
FITS = ("pairs", "dark", "bright", "blur", "obscured", "framing", "rotation", "scene")
BLUR_PROMPT, FINGER_PROMPT = "blur", "obscured"   # flaw_check.PROMPTS keys


def finish(img, res):
    """Square, --res px, JPEG quality 90: the same for real and ours."""
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if img.size != (res, res):
        img = img.resize((res, res), Image.LANCZOS if s > res else Image.BICUBIC)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    return np.asarray(Image.open(buf).convert("RGB"))


def fit_rows(index=None):
    """The fit split's rows with quality flags, after checking that none is a test photo or a near-duplicate."""
    from .data import read_index
    from .flaw_split import read_split, split_rows
    rows = [r for r in split_rows("fit", index) if r["flags"] not in ("unknown", "")]
    split = read_split(index)
    banned = set(read_index("vizwiz_test", index).name) | set(split[split.split != "fit"].name)
    leaked = {r["name"] for r in rows} & banned
    assert not leaked, f"{len(leaked)} test / val / near-duplicate photos in the fit rows, e.g. {sorted(leaked)[:3]}"
    return rows


def vizwiz_fit_photos(res, rows, flaws=("dark", "bright", "blur", "obscured")):
    """{flaw: images} for the fit rows with that flag."""
    out = {}
    for flaw in flaws:
        paths = [r["path"] for r in rows if FLAG[flaw] in r["flags"].split("|")]
        if len(paths) < 30:
            raise SystemExit(f"Only {len(paths)} fit photos labelled {FLAG[flaw]}: run "
                             "scripts/download_vizwiz_cls.py --all and python -m baselines.flaw_split.")
        imgs = []
        for p in paths:
            img = Image.open(p)
            img.draft("RGB", (res * 4, res * 4))
            imgs.append(finish(img.convert("RGB"), res))
        out[flaw] = np.stack(imgs)
    return out


def count_pairs(rows):
    """p_second (share of photos with one of our six flaws that have two or more) and how often each pair occurs."""
    flagged = [{f for f in FLAWS if FLAG[f] in r["flags"].split("|")} for r in rows]
    flagged = [s for s in flagged if s]
    pairs = {}
    for s in flagged:
        for a in s:
            for b in s:
                if a < b:
                    pairs[f"{a}+{b}"] = pairs.get(f"{a}+{b}", 0) + 1
    total = sum(pairs.values())
    return (sum(len(s) >= 2 for s in flagged) / len(flagged),
            {k: round(v / total, 4) for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])}, len(flagged))


def luminance(arr):
    return arr.astype(np.float32) / 255 @ np.array([0.299, 0.587, 0.114], np.float32)


def log_sharpness(arr):
    from scipy import ndimage
    return np.log10(np.array([ndimage.laplace(g).var() for g in luminance(arr)]) + 1e-6)


def skin_share(arr):
    """Per photo, the share of pixels with a skin / lit-finger hue: red to orange, moderately saturated, not dark."""
    hsv = np.stack([np.asarray(Image.fromarray(a).convert("HSV")) for a in arr]).astype(np.float32) / 255
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    return ((h <= 45) & (s >= 0.2) & (s <= 0.8) & (v >= 0.25)).mean(axis=(1, 2))


def stats(arr, flaw):
    """The statistics a flaw is fitted on (Wasserstein part), one row per photo."""
    lum = luminance(arr)
    if flaw == "dark":
        return [lum.mean(axis=(1, 2)), 0.1 * log_sharpness(arr)]   # 0.1: a sharpness gap counts like a brightness one
    if flaw == "bright":
        return [lum.mean(axis=(1, 2)), (lum > 0.95).mean(axis=(1, 2))]
    if flaw == "obscured":
        return [skin_share(arr)]
    return [log_sharpness(arr)]


class Scorer:
    """Distance of a candidate's photos to the real ones: Wasserstein on stats, plus for blur and obscured the
    difference in mean CLIP probability of the flaw's prompt (when use_clip)."""

    def __init__(self, real, device):
        self.real, self.device, self.clip, self.real_clip = real, device, None, {}

    def clip_mean(self, arr, flaw):
        from .flaw_check import PROMPTS, Clip
        if self.clip is None:
            self.clip = Clip(self.device)
        key = BLUR_PROMPT if flaw == "blur" else FINGER_PROMPT
        return float(self.clip.probs(arr)[:, list(PROMPTS).index(key)].mean())

    def __call__(self, ours, flaw, use_clip=False, clip_only=False):
        from scipy.stats import wasserstein_distance
        w = 0.0 if clip_only else float(sum(wasserstein_distance(a, b) for a, b in
                                            zip(stats(ours, flaw), stats(self.real[flaw], flaw), strict=True)))
        if not use_clip:
            return w, {"wasserstein": w}
        if flaw not in self.real_clip:
            self.real_clip[flaw] = self.clip_mean(self.real[flaw], flaw)
        c = self.clip_mean(ours, flaw)
        return w + abs(c - self.real_clip[flaw]), {"wasserstein": w, "clip": c, "clip_real": self.real_clip[flaw]}


class ClipScorer:
    """Round 3: |CLIP prompt probability ours - real| / real + CLIP KID(ours, real) / CLIP KID(Tiny clean, real),
    against the fit photos with that flag."""

    def __init__(self, real, tiny_clean, device, subsets=20):
        from .flaw_check import Clip
        self.clip, self.subsets = Clip(device), subsets
        self.real = {f: self.clip.embed(v) for f, v in real.items()}
        self.clean = self.clip.embed(tiny_clean)
        self.ref = {f: self.kid(self.clean, v) for f, v in self.real.items()}

    def kid(self, a, b):
        from .flaw_check import kid
        return kid(a, b, np.random.default_rng(1), n_subsets=self.subsets)[0]

    def prompt(self, feats, flaw):
        from .flaw_check import PROMPTS
        return float(self.clip.probs_of(feats)[:, list(PROMPTS).index(flaw)].mean())

    def __call__(self, ours, flaw, kid_only=False):
        f = self.clip.embed(ours)
        k = self.kid(f, self.real[flaw]) / self.ref[flaw]
        if kid_only:
            return k, {"clip_kid_rel": k}
        p, pr = self.prompt(f, flaw), self.prompt(self.real[flaw], flaw)
        return abs(p - pr) / pr + k, {"clip_kid_rel": k, "clip": p, "clip_real": pr}


def make(tiny, flaw, fm, res, seed):
    """Our version of each Tiny photo with this flaw (and a second one as fm says); the same randomness for every
    candidate."""
    out = []
    for i, img in enumerate(tiny):
        rng = np.random.default_rng([seed, i])
        out.append(finish(flawed_photo(img, flaw, rng, fm)[0].convert("RGB"), res))
    return np.stack(out)


def candidates(flaw, base, stage=1, rnd=1):
    """Settings to try (ranges are (value at severity 0, value at severity 1)). rnd 2, 3: those rounds' grids."""
    if rnd == 3 and flaw == "framing":
        return [replace(base, framing_shift=sh, framing_zoom=z, framing_style=st)
                for sh in ((0.12, 0.3), (0.22, 0.5), (0.3, 0.65)) for z in ((1.0, 1.2), (1.1, 1.5), (1.25, 1.9))
                for st in ("surface", "shift", "plain", "close")]
    if rnd == 3 and flaw == "rotation":
        return [replace(base, rotation_right=r, rotation_tilt=t) for r in (0.3, 0.5, 0.7, 0.9)
                for t in ((5.0, 20.0), (10.0, 30.0), (15.0, 45.0), (25.0, 60.0))]
    if rnd == 3 and flaw == "obscured":
        lo, hi = base.obscured_light
        return [replace(base, obscured_cover=(c / 2.5, c), obscured_light=(lo * k, hi * k), obscured_palette=pal,
                        obscured_blur=b)
                for c in (0.45, 0.6, 0.75, 0.9) for k in (0.75, 1.0, 1.25) for pal in ("skin", "lit")
                for b in ((0.04, 0.08), (0.07, 0.12), (0.12, 0.2))]
    if flaw == "scene":
        return [replace(base, p_scene=1.0, scene_scale=sc, scene_match=m, scene_crop=c)
                for sc in ((0.45, 0.7), (0.6, 0.9), (0.8, 1.0)) for m in (0.25, 0.6) for c in ((0.3, 0.7), (0.6, 1.0))]
    if rnd == 2 and flaw == "blur" and stage == 2:
        m, d = base.blur_motion, base.blur_defocus
        return [replace(base, blur_motion_share=sh, blur_grain=(g / 2, g),
                        blur_motion=(m[0] * k, m[1] * k), blur_defocus=(d[0] * k, d[1] * k))
                for sh in (0.15, 0.3, 0.6) for g in (0.0075, 0.015, 0.03) for k in (0.6, 0.8, 1.0)]
    if rnd == 2 and flaw == "obscured":
        lo, hi = base.obscured_light
        return [replace(base, obscured_cover=(c / 2.5, c), obscured_light=(lo * k, hi * k), obscured_sat=sat,
                        obscured_palette=pal)
                for c in (0.45, 0.6, 0.75) for k in (1.0, 1.25, 1.5) for sat in (1.0, 1.4) for pal in ("skin", "lit")]
    if flaw == "dark":
        return [replace(base, dark_light=(a, b), dark_soften=(r / 3, r)) for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85)
                for b in (0.04, 0.08, 0.12, 0.18, 0.25, 0.35) if b < a for r in (0.0, 0.01, 0.02, 0.03)]
    if flaw == "bright":
        # gain < 1: the camera exposes for the light and the rest of the photo comes out darker (down to 0.05)
        return [replace(base, bright_gain=(g0, g), bright_patch=(p / 3, p), bright_glow=(q / 4, q))
                for g0 in (0.3, 0.5, 0.7, 1.0) for g in (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0) if g <= g0 + 0.3
                for p in (0.01, 0.03, 0.06, 0.1, 0.15, 0.25) for q in (0.1, 0.3, 0.6)]
    if flaw == "blur" and stage == 1:
        return [replace(base, blur_motion=(m / 3, m), blur_defocus=(d / 3, d))
                for m in (0.02, 0.04, 0.06, 0.09, 0.13, 0.18) for d in (0.005, 0.01, 0.015, 0.02, 0.03, 0.045)]
    if flaw == "blur":
        m, d = base.blur_motion, base.blur_defocus
        return [replace(base, blur_motion_share=sh, blur_grain=(g / 2, g),
                        blur_motion=(m[0] * k, m[1] * k), blur_defocus=(d[0] * k, d[1] * k))
                for sh in (0.3, 0.6, 0.9) for g in (0.0, 0.006, 0.015) for k in (0.8, 1.0, 1.25)]
    if flaw == "obscured":
        lo, hi = base.obscured_light
        return [replace(base, obscured_cover=(c / 2.5, c), obscured_light=(lo * k, hi * k), obscured_sat=sat)
                for c in (0.3, 0.45, 0.6) for k in (0.8, 1.0, 1.25) for sat in (1.0, 1.4)]
    raise ValueError(flaw)


def fit_round3(flaw, base, tiny, real, clip3, args, results, report, t0):
    """One round-3 fit (ClipScorer); returns the best candidate. scene: averaged over the six flaws, KID part only."""
    flaws = FLAWS if flaw == "scene" else [flaw]

    def loss(fm):
        parts = {f: clip3(make(tiny, f, fm, args.res, args.seed), f, kid_only=flaw == "scene") for f in flaws}
        return float(np.mean([v[0] for v in parts.values()])), {f: v[1] for f, v in parts.items()}
    loss_base, parts_base = loss(replace(base, p_scene=1.0) if flaw == "scene" else base)
    best = None
    for cand in candidates(flaw, base, 1, 3):
        val, parts = loss(cand)
        if best is None or val < best[0]:
            best = (val, cand, parts)
    fitted = replace(best[1], p_scene=base.p_scene) if flaw == "scene" else best[1]
    report["fits"][flaw] = {"n_real": {f: len(real[f]) for f in flaws}, "loss_base": loss_base,
                            "loss_fitted": best[0], "parts_base": parts_base, "parts_fitted": best[2],
                            "scored_by": "round 3 CLIP"}
    print(f"  {flaw:8s} CLIP distance to real (fit split): base {loss_base:.3f} -> fitted {best[0]:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return fitted


def picture(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [f for f in ("dark", "bright", "blur", "obscured") if f in results]
    fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 3.4), squeeze=False)
    labels = {"dark": "brightness", "bright": "brightness", "blur": "sharpness (log10 Laplacian variance)",
              "obscured": "share of skin-hued pixels"}
    for ax, flaw in zip(axes[0], shown, strict=True):
        r = results[flaw]
        for name, arr, color in (("real VizWiz (fit split)", r["real"], "#1F1F1F"), ("base", r["base_imgs"], "#9A968F"),
                                 ("fitted", r["fitted_imgs"], "#C2552B")):
            ax.hist(stats(arr, flaw)[0], bins=30, density=True, alpha=0.5, color=color, label=name)
        ax.set_title(f"{flaw}: distance {r['loss_base']:.3f} → {r['loss_fitted']:.3f}", fontsize=10)
        ax.set_xlabel(labels[flaw])
        ax.set_yticks([])
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=str(FLAW_JSON), help="flaw model to start from (a flaw_model*.json)")
    p.add_argument("--only", nargs="+", choices=FITS, default=list(FITS), help="which fits to run")
    p.add_argument("--version", type=int, default=3, help="version written into the flaw model")
    p.add_argument("--write", default=str(FLAW_JSON), help="where to write the fitted flaw model")
    p.add_argument("--n", type=int, default=300, help="Tiny ImageNet photos per candidate (default 300)")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--index", help="index folder (default <data root>/baselines/index)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="cuda, mps or cpu, for CLIP (default: the best available)")
    p.add_argument("--round", type=int, choices=(1, 2, 3), default=1,
                   help="2: round 2's grids for blur and obscured; 3: framing, rotation, obscured, scene by CLIP")
    p.add_argument("--dry-run", action="store_true", help="report only; don't write the flaw model")
    p.add_argument("--out", help="report folder (default: <data root>/runs/baselines/flaw_calibration)")
    args = p.parse_args(argv)
    t0 = time.time()
    out = Path(args.out) if args.out else runs_dir() / "flaw_calibration"
    out.mkdir(parents=True, exist_ok=True)

    from camawaremoe.utils.device import pick_device

    from .data import tiny_from_index
    rows = fit_rows(args.index)
    base = replace(load_flaw_model(args.base), version=args.version)
    fitted, results, report = base, {}, {"base": args.base, "fits": {}}
    if "pairs" in args.only:
        p_second, pairs, n_flagged = count_pairs(rows)
        fitted = replace(fitted, p_second=round(p_second, 4), pair_weights=pairs)
        report["fits"]["pairs"] = {"n_flagged_photos": n_flagged, "p_second": p_second, "pair_weights": pairs}
        print(f"  pairs: {n_flagged} fit photos with one of our flaws; {100 * p_second:.0f}% have two or more; "
              f"top pairs {dict(list(pairs.items())[:4])}", flush=True)
    image_fits = [f for f in args.only if f != "pairs"]
    real_flaws = sorted(set(FLAWS if "scene" in image_fits else []) | {f for f in image_fits if f != "scene"},
                        key=FLAWS.index)
    real = vizwiz_fit_photos(args.res, rows, real_flaws) if real_flaws else {}
    print("Fit-split photos: " + ", ".join(f"{f} {len(v)}" for f, v in real.items()), flush=True)
    train, _ = tiny_from_index(args.index)
    pick = np.random.default_rng(args.seed).permutation(len(train))[:args.n]
    tiny = [Image.open(train[i][0]).convert("RGB") for i in pick]
    score = Scorer(real, pick_device(args.device))
    clip3 = None
    if args.round == 3:
        clip3 = ClipScorer(real, np.stack([finish(t, args.res) for t in tiny]), pick_device(args.device))

    for flaw in image_fits:
        if args.round == 3 and flaw in ("framing", "rotation", "obscured", "scene"):
            fitted = fit_round3(flaw, fitted, tiny, real, clip3, args, results, report, t0)
            continue
        clip = flaw in ("blur", "obscured")
        clip_only = args.round == 2 and flaw == "obscured"
        base_imgs = make(tiny, flaw, fitted, args.res, args.seed)
        loss_base, parts_base = score(base_imgs, flaw, clip, clip_only)
        stages = [1, 2] if flaw == "blur" else [1]
        best = None
        for stage in stages:
            use_clip = clip and (flaw != "blur" or stage == 2)
            best = None
            for cand in candidates(flaw, fitted, stage, args.round):
                imgs = make(tiny, flaw, cand, args.res, args.seed)
                loss, parts = score(imgs, flaw, use_clip, clip_only)
                if best is None or loss < best[0]:
                    best = (loss, cand, imgs, parts)
            fitted = best[1]
        results[flaw] = {"real": real[flaw], "base_imgs": base_imgs, "fitted_imgs": best[2],
                         "loss_base": loss_base, "loss_fitted": best[0]}
        report["fits"][flaw] = {"n_real": len(real[flaw]), "loss_base": loss_base, "loss_fitted": best[0],
                                "parts_base": parts_base, "parts_fitted": best[3]}
        print(f"  {flaw:8s} distance to real (fit split): base {loss_base:.3f} -> fitted {best[0]:.3f} "
              f"{best[3]} ({time.time() - t0:.0f}s)", flush=True)

    constants = flaw_model_dict(fitted)
    report.update(constants=constants, fitted_on="vizwiz_flaw_split.csv split == fit (no test photo or near-duplicate)",
                  res=args.res, n_tiny=args.n)
    if not args.dry_run:
        Path(args.write).write_text(json.dumps(report, indent=2) + "\n")
    (out / "flaw_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    if results:
        picture(results, out / "flaw_calibration.png")
    keys = {"dark": ["dark_light", "dark_soften"], "bright": ["bright_gain", "bright_patch", "bright_glow"],
            "blur": ["blur_motion", "blur_defocus", "blur_motion_share", "blur_grain"],
            "obscured": ["obscured_cover", "obscured_light", "obscured_sat", "obscured_palette", "obscured_blur"],
            "framing": ["framing_shift", "framing_zoom", "framing_style"],
            "rotation": ["rotation_right", "rotation_tilt"],
            "scene": ["scene_scale", "scene_match", "scene_crop"]}

    def fmt(v):
        return f"{v[0]:.3g} → {v[1]:.3g}" if isinstance(v, list) else v if isinstance(v, str) else f"{v:.3g}"
    lines = [f"# Flaw calibration (version {args.version}) against the fit split of VizWiz", "",
             f"Base: {args.base}. Fit photos: VizWiz-Classification photos of split fit (no test photo, no "
             "near-duplicate of one, no val photo).", "",
             "| Flaw | Fit photos | Distance, base | Distance, fitted | Fitted |", "|---|---:|---:|---:|---|"]
    for f, r in report["fits"].items():
        if f == "pairs":
            continue
        n_real = sum(r["n_real"].values()) if isinstance(r["n_real"], dict) else r["n_real"]
        lines.append(f"| {f} | {n_real} | {r['loss_base']:.3f} | {r['loss_fitted']:.3f} | "
                     + "; ".join(f"{k} {fmt(constants[k])}" for k in keys[f]) + " |")
    if "pairs" in report["fits"]:
        pr = report["fits"]["pairs"]
        lines += ["", f"Second flaw: p_second = {pr['p_second']:.3f} ({pr['n_flagged_photos']} fit photos with one of "
                  "our flaws). Pair shares: " + ", ".join(f"{k} {v:.3f}" for k, v in pr["pair_weights"].items()) + "."]
    lines += ["", "Distance: Wasserstein on brightness (+ 0.1 x log sharpness) for dark, brightness + blown-out share "
              "for bright, log sharpness for blur, skin-hued share for obscured; blur and obscured add |difference in "
              "mean CLIP probability of their prompt|. Round 3 (framing, rotation, obscured, scene): |CLIP prompt "
              "probability ours - real| / real + CLIP-feature KID(ours, real) / KID(Tiny clean, real) (scene: the KID "
              "part, averaged over the six flaws). Lower = closer. Picture: flaw_calibration.png.",
              "" if args.dry_run else f"Written to {args.write}."]
    (out / "flaw_calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
