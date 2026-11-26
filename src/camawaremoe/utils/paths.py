"""Where the repo and the data live.

Data (generated images, downloaded datasets, run outputs) is never stored in git. Its
location differs per machine and per person, so it comes from the CAMAWAREMOE_DATA_ROOT
environment variable, defaulting to <repo>/data (which is git-ignored).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # src/camawaremoe/utils/paths.py -> repo
DATA_ROOT_ENV = "CAMAWAREMOE_DATA_ROOT"


def data_root():
    return Path(os.environ.get(DATA_ROOT_ENV, REPO_ROOT / "data")).expanduser()


def resolve_data_path(path):
    """Absolute paths are kept; relative paths are taken relative to the data root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else data_root() / path


def resolve_repo_path(path):
    """Absolute paths are kept; relative paths are taken relative to the repo root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path
