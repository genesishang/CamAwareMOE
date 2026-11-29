"""Calibrate the camera simulation (augment.CameraModel) to real ImageNet-ES photos.

    python scripts/calibrate_camera.py                 # fit, check, save table + picture
    python scripts/calibrate_camera.py --skip-probe    # without Genesis's realism probe

Fit (ES role=train, capture=manual only; never tune or test):
    A sample stratified by setting (default 30 photos per setting x 64 settings x
    2 lights). Each photo's clean original (ref_path) and the real photo are
    both shrunk to 64x64, the size our Tiny-ImageNet training images have. The
    original is run through augment.simulate_camera with the photo's real ISO /
    shutter / aperture and light, and simulated vs real are compared per
    (light, setting) on
        brightness  mean luminance
        noise       std of the image minus a blurred copy
        sharpness   variance of the Laplacian
    Fitted constants: exposure reference, exposure_power, l5 light gain (l1 = 1),
    shot_noise, read_noise, shake_px_per_s.

Check (ES role=tune, never used for fitting), real tune photos vs
    (a) their clean originals, (b) simulated with the old default constants,
    (c) simulated with the fitted constants:
    per-setting statistic errors, LPIPS (paired), FID, and, if it runs,
    Genesis's realism probe AUC (0.5 = can't tell fake from real).

The fitted constants go to configs/camera_model.json (which augment.py loads)
only if they beat the old defaults on both LPIPS and FID on the tune scenes;
otherwise the old defaults are kept. Always written:
    results/camera_calibration.md     the tables
    results/camera_calibration.png    real vs simulated for a few settings
    results/camera_calibration_fit.json   the fitted constants and all numbers
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from augment import (CAMERA_JSON, CameraModel, camera_model_dict, exposure_value,  # noqa: E402
                     linear_to_srgb, simulate_camera, srgb_to_linear)
from data import es_rows  # noqa: E402

SIZE = 64
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
LAPLACE = np.array([[[0, 1, 0], [1, -4, 1], [0, 1, 0]]], dtype=np.float32)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def stratified(rows, per_cell, seed=0):
    """per_cell photos from every (light, setting) cell, scenes rotated so
    consecutive cells use different scenes."""
    scenes = sorted(rows.scene_id.unique())
    np.random.default_rng(seed).shuffle(scenes)
    parts = []
    for c, (_, cell) in enumerate(rows.groupby(["light", "param_k"])):
        pick = {scenes[(c * per_cell + j) % len(scenes)] for j in range(per_cell)}
        parts.append(cell[cell.scene_id.isin(pick)])
    import pandas as pd
    return pd.concat(parts).reset_index(drop=True)


def load_small(path):
    img = Image.open(path).convert("RGB")
    return np.asarray(img.resize((SIZE, SIZE), Image.BICUBIC), dtype=np.uint8)


def load_pairs(rows, pool):
    real = np.stack(pool.map(load_small, rows.path.tolist(), chunksize=32))
    ref = np.stack(pool.map(load_small, rows.ref_path.tolist(), chunksize=32))
    return real, ref


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def image_stats(arr_u8):
    """Per image: brightness, noise, sharpness on the luminance channel."""
    y = (arr_u8.astype(np.float32) / 255.0) @ LUMA                     # (N, H, W)
    bright = y.mean(axis=(1, 2))
    noise = (y - ndimage.gaussian_filter(y, sigma=(0, 1, 1))).std(axis=(1, 2))
    sharp = ndimage.convolve(y, LAPLACE, mode="reflect").var(axis=(1, 2))
    return np.stack([bright, noise, sharp], axis=1)


def cell_means(stats, rows):
    keys = list(zip(rows.light, rows.param_k))
    cells = {}
    for k, s in zip(keys, stats):
        cells.setdefault(k, []).append(s)
    return {k: np.mean(v, axis=0) for k, v in cells.items()}


def cell_errors(sim_cells, real_cells):
    """Average over cells: |brightness diff| (0-1 scale), |log ratio| of noise
    and of sharpness, and the combined loss we minimise."""
    # Floors: in near-black or near-white photos noise and sharpness are ~0, and
    # differences below these (barely visible) levels should not dominate.
    eps_noise, eps_sharp = 0.003, 0.002
    db, dn, ds = [], [], []
    for k, r in real_cells.items():
        s = sim_cells[k]
        db.append(abs(s[0] - r[0]))
        dn.append(abs(math.log((s[1] + eps_noise) / (r[1] + eps_noise))))
        ds.append(abs(math.log((s[2] + eps_sharp) / (r[2] + eps_sharp))))
    db, dn, ds = map(np.array, (db, dn, ds))
    # A 2-point brightness error counts like a 10% noise or sharpness error.
    loss = float(np.mean((db / 0.02) ** 2 + (dn / 0.1) ** 2 + (ds / 0.1) ** 2))
    return {"brightness_abs": float(db.mean()), "noise_logratio": float(dn.mean()),
            "sharpness_logratio": float(ds.mean()), "loss": loss}


# --------------------------------------------------------------------------
# Simulation (parallel)
# --------------------------------------------------------------------------
def _sim_one(args):
    ref, settings, light, cam_dict, seed = args
    cam = CameraModel(**cam_dict)
    out, _ = simulate_camera(Image.fromarray(ref), settings, np.random.default_rng(seed), cam, light)
    return np.asarray(out, dtype=np.uint8)


def simulate_set(ref, rows, cam, pool, seed=0):
    jobs = [(ref[i], {"iso": float(r.iso), "shutter": float(r.shutter), "aperture": float(r.aperture)},
             r.light, camera_model_dict(cam), [seed, i]) for i, r in enumerate(rows.itertuples())]
    return np.stack(pool.map(_sim_one, jobs, chunksize=16))


def evaluate_cam(cam, ref, rows, real_cells, pool):
    sim = simulate_set(ref, rows, cam, pool)
    return cell_errors(cell_means(image_stats(sim), rows), real_cells)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------
def make_cam(base, shift, power, l5_gain, shot=None, read=None, shake=None):
    """CameraModel with the exposure reference moved by 2^shift (via ref_shutter)."""
    d = CameraModel()
    kw = dict(ref_shutter=d.ref_shutter * 2.0 ** shift, exposure_power=power,
              light_gain={"l1": 1.0, "l5": float(l5_gain)})
    if shot is not None:
        kw.update(shot_noise=shot, read_noise=read, shake_px_per_s=shake)
    return replace(base, **kw)


def fit_brightness(ref, rows, real_cells, log):
    """Exact grid search over (shift, power, l5 gain) using a brightness lookup
    table per image (brightness as a function of log2 gain)."""
    lin = srgb_to_linear(ref.astype(np.float32) / 255.0)
    grid = np.arange(-16, 10.01, 0.1)                                   # log2 gain
    table = np.empty((len(ref), len(grid)), dtype=np.float32)
    for j, g in enumerate(grid):
        table[:, j] = (linear_to_srgb(lin * 2.0 ** g) @ LUMA).mean(axis=(1, 2))
    d = CameraModel()
    logE = np.log2([exposure_value(r.iso, r.shutter, r.aperture) for r in rows.itertuples()])
    logE0 = math.log2(d.ref_exposure)
    is_l5 = (rows.light == "l5").to_numpy()
    cells = list(zip(rows.light, rows.param_k))
    keys = list(real_cells)
    idx_of = {k: i for i, k in enumerate(keys)}
    cell_idx = np.array([idx_of[c] for c in cells])
    counts = np.bincount(cell_idx, minlength=len(keys))
    target = np.array([real_cells[k][0] for k in keys])
    rows_i = np.arange(len(ref))

    def bright_loss(shift, power, l5):
        lg = power * (logE - logE0 - shift) + np.where(is_l5, math.log2(l5), 0.0)
        pos = np.clip((lg - grid[0]) / 0.1, 0, len(grid) - 1.001)
        lo = pos.astype(int)
        frac = pos - lo
        b = table[rows_i, lo] * (1 - frac) + table[rows_i, lo + 1] * frac
        m = np.bincount(cell_idx, weights=b, minlength=len(keys)) / counts
        return float(np.mean(((m - target) / 0.02) ** 2))

    best = (float("inf"), None)
    for shift in np.arange(-8, 8.01, 0.25):
        for power in np.arange(0.1, 1.201, 0.05):
            for l5 in 2.0 ** np.arange(-3, 2.01, 0.1):
                loss = bright_loss(shift, power, l5)
                if loss < best[0]:
                    best = (loss, (float(shift), float(power), float(l5)))
    log(f"  brightness fit: shift {best[1][0]:+.2f} stops, power {best[1][1]:.2f}, "
        f"l5 gain {best[1][2]:.2f} (brightness-only loss {best[0]:.2f}; "
        f"old defaults {bright_loss(0.0, d.exposure_power, 1.0):.2f})")
    return best[1]


def fit(ref, rows, real_cells, pool, log):
    t0 = time.time()
    shift, power, l5 = fit_brightness(ref, rows, real_cells, log)
    base = CameraModel()

    # Noise and blur: coarse grid with the brightness constants fixed.
    best = (float("inf"), None)
    for shot in [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
        for read in [0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
            for shake in [0.0, 0.1, 0.3, 0.6, 1.2, 2.5]:
                cam = make_cam(base, shift, power, l5, shot, read, shake)
                e = evaluate_cam(cam, ref, rows, real_cells, pool)
                if e["loss"] < best[0]:
                    best = (e["loss"], [shift, power, l5, shot, read, shake])
    log(f"  noise/blur grid: shot {best[1][3]:g}, read {best[1][4]:g}, shake {best[1][5]:g} "
        f"(loss {best[0]:.2f}, {time.time() - t0:.0f}s)")

    # Local refinement of everything together (coordinate search).
    x = best[1]
    steps = [0.25, 0.05, 1.1, 1.6, 1.6, 1.5]          # additive for shift/power, else factors
    additive = [True, True, False, False, False, False]
    floors = [None, 0.05, 0.05, 1e-5, 1e-5, 0.02]
    for rnd in range(3):
        improved = False
        for i in range(6):
            for sign in (+1, -1):
                y = list(x)
                if additive[i]:
                    y[i] = x[i] + sign * steps[i]
                else:
                    base_v = x[i] if x[i] > 0 else floors[i]
                    y[i] = base_v * (steps[i] if sign > 0 else 1 / steps[i])
                if floors[i] is not None and y[i] < floors[i] and not (i >= 3 and x[i] == 0):
                    y[i] = floors[i]
                e = evaluate_cam(make_cam(base, *y), ref, rows, real_cells, pool)
                if e["loss"] < best[0] - 1e-6:
                    best, x, improved = (e["loss"], y), y, True
        log(f"  refine round {rnd + 1}: loss {best[0]:.2f}")
        if not improved:
            break
    return make_cam(base, *x)


# --------------------------------------------------------------------------
# Checks on the tune scenes
# --------------------------------------------------------------------------
def to_tensor(arr):
    import torch
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def lpips_score(real, other, device):
    import lpips
    import torch
    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(real), 256):
            a = to_tensor(real[i:i + 256]).to(device) * 2 - 1
            b = to_tensor(other[i:i + 256]).to(device) * 2 - 1
            out.append(net(a, b).flatten().cpu())
    return float(torch.cat(out).mean())


def fid_score(real, other, device):
    import torch
    from pytorch_fid.fid_score import calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    def acts(arr):
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), 100):
                out.append(model(to_tensor(arr[i:i + 100]).to(device))[0].squeeze(-1).squeeze(-1).cpu())
        a = torch.cat(out).numpy().astype(np.float64)
        return a.mean(0), np.cov(a, rowvar=False)
    m1, s1 = acts(real)
    m2, s2 = acts(other)
    return float(calculate_frechet_distance(m1, s1, m2, s2))


def save_set(arr, folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, a in enumerate(arr):
        p = folder / f"{i:05d}.png"
        Image.fromarray(a).save(p)
        paths.append(str(p))
    import pandas as pd
    csv = folder.with_suffix(".csv")
    pd.DataFrame({"path": paths}).to_csv(csv, index=False)
    return csv


def realism_probe(real_csv, fake_csv, worktree, device, log):
    """Genesis's gan.realism_probe, run from his worktree. Returns AUC or None."""
    cwd = Path(worktree) / "camera-moe"
    if not (cwd / "gan" / "realism_probe.py").exists():
        log(f"  realism probe: {cwd} not found, skipped")
        return None
    cmd = [sys.executable, "-m", "gan.realism_probe", "--real", str(real_csv), "--fake", str(fake_csv),
           "--res", str(SIZE), "--device", device, "--workers", "2"]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=3600)
    text = r.stdout + r.stderr
    import re
    m = re.findall(r"held-out accuracy [0-9.]+\s+AUC ([0-9.]+)", text)  # last epoch's AUC
    if r.returncode != 0 or not m:
        log(f"  realism probe failed (exit {r.returncode}): {text.strip()[-400:]}")
        return None
    return float(m[-1])


def picture(rows, real, ref, sim_old, sim_new, path, n_settings=6, n_scenes=2):
    """Grid: for a few settings (dark to bright, high ISO, long shutter),
    columns original | real | old default | fitted, for n_scenes scenes."""
    from augment import exposure_value as ev
    rows = rows.assign(ev=[ev(r.iso, r.shutter, r.aperture) for r in rows.itertuples()])
    chosen = []
    by_ev = rows.groupby("param_k").ev.first().sort_values()
    picks = list(by_ev.index[np.linspace(0, len(by_ev) - 1, n_settings - 2).round().astype(int)])
    picks += [rows.loc[rows.iso.idxmax(), "param_k"], rows.loc[rows.shutter.idxmax(), "param_k"]]
    for k in dict.fromkeys(picks):
        sub = rows[(rows.param_k == k) & (rows.light == "l1")].head(n_scenes)
        chosen.append((k, sub.index.tolist()))
    z, pad, top, left = 2, 4, 18, 150
    cols = ["original", "real", "old default", "fitted"]
    W = left + n_scenes * (len(cols) * (SIZE * z + pad) + 12)
    H = top + len(chosen) * (SIZE * z + pad) + 4
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for s in range(n_scenes):
        for c, name in enumerate(cols):
            d.text((left + s * (len(cols) * (SIZE * z + pad) + 12) + c * (SIZE * z + pad), 3), name, fill="black")
    for r, (k, idxs) in enumerate(chosen):
        row = rows.loc[idxs[0]]
        y = top + r * (SIZE * z + pad)
        shutter = f"1/{1 / row.shutter:.0f}s" if row.shutter < 0.1 else f"{row.shutter:g}s"
        d.text((4, y + 4), f"param_{k}\nISO {row.iso:g}\n{shutter}", fill="black")
        d.text((4, y + 46), f"f/{row.aperture:g}  light l1", fill="black")
        for s, i in enumerate(idxs):
            for c, arr in enumerate([ref, real, sim_old, sim_new]):
                x = left + s * (len(cols) * (SIZE * z + pad) + 12) + c * (SIZE * z + pad)
                canvas.paste(Image.fromarray(arr[i]).resize((SIZE * z, SIZE * z), Image.NEAREST), (x, y))
    canvas.save(path)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit-per-cell", type=int, default=30)
    p.add_argument("--search-per-cell", type=int, default=10, help="smaller sample for the grid search")
    p.add_argument("--check-per-cell", type=int, default=20)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--worktree", default=str(ROOT.parent / "genesis-gan"))
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    notes = []

    def log(msg):
        print(msg, flush=True)
        notes.append(msg)

    with Pool(args.workers) as pool:
        # ---- fit on train scenes ----
        train = es_rows("train", "manual")
        fit_rows = stratified(train, args.fit_per_cell, seed=0)
        log(f"Fit sample: {len(fit_rows)} train-scene manual photos "
            f"({fit_rows.scene_id.nunique()} scenes, {fit_rows.groupby(['light', 'param_k']).ngroups} cells)")
        real_f, ref_f = load_pairs(fit_rows, pool)
        real_cells_f = cell_means(image_stats(real_f), fit_rows)
        search = fit_rows.groupby(["light", "param_k"]).head(args.search_per_cell)
        idx = search.index.to_numpy()
        search = search.reset_index(drop=True)
        log("Fitting ...")
        fitted = fit(ref_f[idx], search, cell_means(image_stats(real_f[idx]), search), pool, log)
        fit_errs = {name: evaluate_cam(cam, ref_f, fit_rows, real_cells_f, pool)
                    for name, cam in [("old default", CameraModel()), ("fitted", fitted)]}
        log(f"Fitted constants: {camera_model_dict(fitted)}")

        # ---- check on tune scenes ----
        tune = stratified(es_rows("tune", "manual"), args.check_per_cell, seed=1)
        log(f"Check sample: {len(tune)} tune-scene manual photos ({tune.scene_id.nunique()} scenes)")
        real_t, ref_t = load_pairs(tune, pool)
        sim_old = simulate_set(ref_t, tune, CameraModel(), pool, seed=1)
        sim_new = simulate_set(ref_t, tune, fitted, pool, seed=1)

    real_cells_t = cell_means(image_stats(real_t), tune)
    sets = {"(a) clean original": ref_t, "(b) old default": sim_old, "(c) fitted": sim_new}
    check = {}
    for name, arr in sets.items():
        check[name] = cell_errors(cell_means(image_stats(arr), tune), real_cells_t)
    import torch
    dev = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    for name, arr in sets.items():
        check[name]["lpips"] = lpips_score(real_t, arr, dev)
        check[name]["fid"] = fid_score(real_t, arr, dev)
        log(f"  {name}: LPIPS {check[name]['lpips']:.3f}, FID {check[name]['fid']:.1f}")

    if not args.skip_probe:
        cal = ROOT / "data" / "calibration"
        real_csv = save_set(real_t, cal / "real_tune")
        for name, arr, folder in [("(a) clean original", ref_t, "original"),
                                  ("(b) old default", sim_old, "sim_default"),
                                  ("(c) fitted", sim_new, "sim_fitted")]:
            fake_csv = save_set(arr, cal / folder)
            check[name]["probe_auc"] = realism_probe(real_csv, fake_csv, args.worktree, dev, log)
            log(f"  {name}: realism probe AUC {check[name]['probe_auc']}")

    old, new = check["(b) old default"], check["(c) fitted"]
    adopt = new["lpips"] < old["lpips"] and new["fid"] < old["fid"]
    if adopt:
        CAMERA_JSON.parent.mkdir(exist_ok=True)
        CAMERA_JSON.write_text(json.dumps({
            "constants": camera_model_dict(fitted),
            "fitted_on": f"{len(fit_rows)} ImageNet-ES train-scene manual photos at {SIZE}x{SIZE}",
            "made_by": "scripts/calibrate_camera.py"}, indent=2) + "\n")
        log(f"Fitted constants are closer to real on LPIPS and FID: saved {CAMERA_JSON}")
    else:
        log("Fitted constants are NOT closer to real on both LPIPS and FID: old defaults kept "
            f"(configs/camera_model.json not written)")

    (results / "camera_calibration_fit.json").write_text(json.dumps(
        {"fitted": camera_model_dict(fitted), "old_default": camera_model_dict(CameraModel()),
         "adopted": adopt, "fit_sample": fit_errs, "tune_check": check, "log": notes}, indent=2))
    picture(tune, real_t, ref_t, sim_old, sim_new, results / "camera_calibration.png")

    def fmt(v, f):
        return "" if v is None else format(v, f)
    lines = ["# Camera simulation calibration (Check 01)", "",
             f"Fitted on {len(fit_rows)} ES train-scene manual photos "
             f"({fit_rows.groupby(['light', 'param_k']).ngroups} light x setting cells), "
             f"checked on {len(tune)} tune-scene manual photos ({tune.scene_id.nunique()} scenes, never used "
             f"for fitting). Everything at {SIZE}x{SIZE}, the size of our Tiny-ImageNet training images.", "",
             "## Constants", "", "| Constant | Old default | Fitted |", "|---|---:|---:|"]
    od, fd = camera_model_dict(CameraModel()), camera_model_dict(fitted)
    for k in od:
        if k == "light_gain":
            for l in ("l1", "l5"):
                lines.append(f"| light gain {l} | {od[k][l]:.3g} | {fd[k][l]:.3g} |")
        else:
            lines.append(f"| {k} | {od[k]:.4g} | {fd[k]:.4g} |")
    lines += ["", "## Fit sample (train scenes): per-setting error, lower is better", "",
              "| Constants | Brightness error (0-1) | Noise error (log ratio) | Sharpness error (log ratio) | Loss |",
              "|---|---:|---:|---:|---:|"]
    for name, e in fit_errs.items():
        lines.append(f"| {name} | {e['brightness_abs']:.3f} | {e['noise_logratio']:.2f} | "
                     f"{e['sharpness_logratio']:.2f} | {e['loss']:.1f} |")
    lines += ["", "## Check on tune scenes (real tune photos vs each set), lower is better except AUC", "",
              "| Compared with real | Brightness error | Noise error | Sharpness error | LPIPS | FID | Probe AUC (0.5 = can't tell) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, e in check.items():
        lines.append(f"| {name} | {e['brightness_abs']:.3f} | {e['noise_logratio']:.2f} | "
                     f"{e['sharpness_logratio']:.2f} | {e['lpips']:.3f} | {e['fid']:.1f} | "
                     f"{fmt(e.get('probe_auc'), '.3f')} |")
    lines += ["", f"**Decision:** {'fitted constants adopted (configs/camera_model.json)' if adopt else 'old defaults kept: the fitted constants were not closer on both LPIPS and FID'}.",
              "", "Errors are averaged over light x setting cells: brightness = |mean luminance difference| "
              "on a 0-1 scale; noise and sharpness = |log(simulated / real)| (0.10 is about 10% off). "
              "LPIPS compares each real photo with its own simulated version; FID compares the two sets.",
              "", "Picture: results/camera_calibration.png (original | real | old default | fitted).", ""]
    (results / "camera_calibration.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
