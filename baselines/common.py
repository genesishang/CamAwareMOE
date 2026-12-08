"""Where the baselines read and write, and small helpers they share.

    <data root>/baselines/index/     the splits (python -m baselines.index)
    <data root>/runs/baselines/      one folder per run (train, classifier), plus the tables
    configs/baselines/camera_model.json   the calibrated camera simulation (in git)
"""

import random
from pathlib import Path

import numpy as np
import torch

from camawaremoe.utils.paths import REPO_ROOT, data_root, resolve_data_path

INDEX = "baselines/index"
RUNS = "runs/baselines"
CAMERA_JSON = REPO_ROOT / "configs" / "baselines" / "camera_model.json"
FLAW_JSON = REPO_ROOT / "configs" / "baselines" / "flaw_model.json"
FLAW_JSON_V2 = REPO_ROOT / "configs" / "baselines" / "flaw_model_v2.json"   # version 2, kept to reproduce it
FLAW_JSON_V3 = REPO_ROOT / "configs" / "baselines" / "flaw_model_v3.json"   # version 3, kept to reproduce it
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def index_dir(path=None):
    return resolve_data_path(path or INDEX)


def runs_dir(path=None):
    return resolve_data_path(path or RUNS)


def stored_path(path):
    """A path as the index stores it: relative to the data root when under it, so an index made on
    one machine works on another with the data root elsewhere."""
    path = Path(path)
    try:
        return path.resolve().relative_to(data_root().resolve()).as_posix()
    except ValueError:
        return str(path)


def set_name(src):
    """Short name of an extra training set: a run folder's name or a CSV's stem, except an
    index_<role>.csv, which takes the folder it sits in
    (synthetic/systematic_mixed/index_train.csv -> systematic_mixed)."""
    p = Path(str(src).rstrip("/"))
    if p.suffix.lower() == ".csv" and p.stem.startswith("index_"):
        return p.parent.name
    return p.stem


def set_seed(seed):
    """Same seed -> same data order, damage and starting head weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """pytorch-fid's calculate_frechet_distance, written out: theirs calls scipy.linalg.sqrtm with `disp`, which
    SciPy 1.18 removed. ||mu1 - mu2||^2 + Tr(S1 + S2 - 2 sqrt(S1 S2)), with eps on the diagonals if S1 S2 is
    singular. Clamped at 0: identical sets otherwise come out a rounding error below it (printed -0.00)."""
    from scipy import linalg
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError(f"FID of features of different sizes: {mu1.shape} vs {mu2.shape}")
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(len(sigma1)) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"FID: imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    diff = mu1 - mu2
    return max(0.0, float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)))


def fid(a, b, eps=1e-6):
    """FID between two feature sets (rows = images): Gaussians fitted to each, then frechet_distance."""
    return frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False), eps)
