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
