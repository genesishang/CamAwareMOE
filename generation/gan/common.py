"""Shared by the GAN steps: the config, where a run's files go, and its image lists."""

import json
import sys
from pathlib import Path

from camawaremoe.utils.config import load_config
from camawaremoe.utils.io import read_jsonl
from camawaremoe.utils.paths import data_root, resolve_data_path

MODES = ("gan_es", "cyclegan")
DEFAULT_CONFIG = "configs/generate/gan_es.yaml"


def load_gan_config(path=None):
    cfg = load_config(path or DEFAULT_CONFIG)
    if cfg.get("mode") not in MODES:
        sys.exit(f"{path or DEFAULT_CONFIG}: generation.gan needs mode {' or '.join(MODES)}, "
                 f"not {cfg.get('mode')!r} (FLUX configs run with generation.generate)")
    return cfg


def run_dir(cfg):
    """<data root>/<output_dir>: everything the run makes."""
    return resolve_data_path(cfg["output_dir"])


def index_dir(cfg):
    return run_dir(cfg) / "index"


def model_dir(cfg):
    return run_dir(cfg) / "model"


def checkpoint(cfg):
    return model_dir(cfg) / "last.pt"


def snapshots(cfg):
    """Generator-only checkpoints saved during training (train.snapshot_every), oldest first."""
    return sorted(model_dir(cfg).glob("G_epoch*.pt"))


def resolve_checkpoint(cfg, name=None):
    """--checkpoint: None = last.pt; otherwise a file name in model/ (e.g. G_epoch08.pt) or a path."""
    if not name:
        return checkpoint(cfg)
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = model_dir(cfg) / name
    if not path.exists():
        found = ", ".join(p.name for p in [checkpoint(cfg), *snapshots(cfg)] if p.exists()) or "none"
        sys.exit(f"No checkpoint {name}. In {model_dir(cfg)}: {found}.")
    return path


def checkpoint_tag(cfg, path):
    """'' for last.pt, '_G_epoch08' for a snapshot: added to file names of results about that checkpoint."""
    return "" if Path(path) == checkpoint(cfg) else f"_{Path(path).stem}"


def done_marker(cfg):
    """Written when training finishes. A checkpoint without it is from a stopped training (the
    trainers save as they go), which generate refuses to use."""
    return model_dir(cfg) / "train_done.json"


def data_path(path):
    """A path as stored in the index: relative to the data root when under it, so an index made on one
    machine works on another with the data root elsewhere."""
    path = Path(path)
    try:
        return path.resolve().relative_to(data_root().resolve()).as_posix()
    except ValueError:
        return str(path)


def read_index(cfg, name):
    """index/<name>.jsonl rows, with "path" (and "ref_path") made absolute."""
    path = index_dir(cfg) / f"{name}.jsonl"
    rows = read_jsonl(path)
    if not rows:
        sys.exit(f"{path} not found or empty: run python -m generation.gan.index --config <this config> first.")
    for r in rows:
        for key in ("path", "ref_path"):
            if key in r:
                r[key] = str(resolve_data_path(r[key]))
    return rows


def guard_settings(path, settings, force, what):
    """Refuse to mix outputs made with different settings: settings are saved next to the outputs, and a
    later call with different ones stops unless force is set."""
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != settings and not force:
        sys.exit(f"{path.parent} holds {what} made with different settings. Use a new output_dir in a new "
                 "config, or --force to replace them.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=1, default=str))
