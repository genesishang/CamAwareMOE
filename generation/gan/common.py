"""Shared by the GAN steps (and their diffusion versions, generation.diffusion): the config, where a run's
files go, and its image lists.

Modes: gan_es (GAN 1, camera settings) and cyclegan (GAN 2, VizWiz look); diff_es and diff_vizwiz are the
diffusion versions of the same two jobs. The paired modes (gan_es, diff_es) learn from ImageNet-ES pairs
and get the per-setting checks; the other two learn a look from VizWiz photos."""

import json
import sys
from pathlib import Path

from camawaremoe.utils.config import load_config
from camawaremoe.utils.io import read_jsonl
from camawaremoe.utils.paths import data_root, resolve_data_path

MODES = ("gan_es", "cyclegan", "diff_es", "diff_vizwiz")
PAIRED = ("gan_es", "diff_es")
DEFAULT_CONFIG = "configs/generate/gan_es_v2.yaml"


def load_gan_config(path=None):
    cfg = load_config(path or DEFAULT_CONFIG)
    if cfg.get("mode") not in MODES:
        sys.exit(f"{path or DEFAULT_CONFIG}: generation.gan needs mode {', '.join(MODES)}, "
                 f"not {cfg.get('mode')!r} (FLUX configs run with generation.generate)")
    return cfg


def paired(cfg):
    """True for the camera-settings modes, which learn from ImageNet-ES pairs (gan_es, diff_es)."""
    return cfg["mode"] in PAIRED


def run_dir(cfg):
    """<data root>/<output_dir>: everything the run makes."""
    return resolve_data_path(cfg["output_dir"])


def part_suffix(cfg):
    """'_pc<N>_p<k>' for a class-balanced part (generate.per_class / generate.part), else ''."""
    g = cfg.get("generate") or {}
    return f"_pc{int(g['per_class'])}_p{int(g.get('part') or 0)}" if g.get("per_class") else ""


def images_dir(cfg):
    """Where generate writes images/ and metadata.jsonl: the run folder, or for a part a folder of its own inside
    it, <output_dir>/<name>_pc<N>_p<k>/ (e.g. synthetic/diff_es/diff_es_pc150_p0/), so each set sits with the model
    that made it and is still a set of its own (its own metadata, index_train.csv and checks; copy it alone)."""
    run = run_dir(cfg)
    return run / (run.name + part_suffix(cfg)) if part_suffix(cfg) else run


def add_part_args(p):
    p.add_argument("--per-class", type=int, help="N clean images per class (overrides generate.per_class)")
    p.add_argument("--part", type=int,
                   help="with --per-class: which disjoint slice, 0, 1, 2, ... (overrides generate.part)")
    p.add_argument("--settings", choices=["mix", "grid", "uniform", "auto"],
                   help="camera modes: the cameras to make images with (overrides generate.settings); "
                        "grid = a random es-val setting per image, auto = auto-exposure only")


def apply_part_args(cfg, args):
    """Put --per-class / --part / --settings into the config, where the rest of the code (and the guard)
    reads them."""
    if args.per_class is not None:
        cfg["generate"]["per_class"] = args.per_class
    if args.part is not None:
        cfg["generate"]["part"] = args.part
    if getattr(args, "settings", None) is not None:
        if not paired(cfg):
            sys.exit("--settings is for the camera modes (gan_es, diff_es): the others make no camera settings.")
        cfg["generate"]["settings"] = args.settings
    if cfg["generate"].get("part") and not cfg["generate"].get("per_class"):
        sys.exit("--part / generate.part needs --per-class / generate.per_class (images per class in each part).")
    return cfg


def index_dir(cfg):
    return run_dir(cfg) / "index"


def model_dir(cfg):
    return run_dir(cfg) / "model"


def checkpoint(cfg):
    return model_dir(cfg) / "last.pt"


def snapshots(cfg):
    """Generator-only checkpoints saved during training (train.snapshot_every), oldest first."""
    return sorted(model_dir(cfg).glob("G_epoch*.pt"))


# In a set folder: the set holds Genesis's images (generation.gan.import_sets), so generate leaves it alone.
IMPORTED = "imported.json"

# What the checks write in model/ about one trained model (per checkpoint: '' or '_G_epochNN' in the name). Training
# deletes them: scripts/gan_pipeline.sh skips a check whose file exists, so an old model's result mustn't pass for a
# new one's. check_pairs.png isn't among them: it checks the data, not the model.
MODEL_RESULTS = ("eval_per_setting*.csv", "extra_checks*.json", "settings_scatter*.png", "strength_sweep.png",
                 "realism.json")


def stale_results(cfg):
    """The check results in model/ (MODEL_RESULTS), e.g. to delete before training a new model."""
    return sorted({p for pattern in MODEL_RESULTS for p in model_dir(cfg).glob(pattern)})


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


def train_settings(cfg):
    """What a trained model depends on: saved as model/train_config.json, compared before reusing a model."""
    # micro_batch only splits a batch to save memory (the same updates), so changing it keeps the model.
    used = {"mode": cfg["mode"], "seed": cfg["seed"], "data": cfg["data"],
            "train": {k: v for k, v in cfg["train"].items() if k != "micro_batch"}}
    if "model" in cfg:  # diffusion modes: the architecture / base weights
        used["model"] = cfg["model"]
    return used


def model_state(cfg):
    """none, stopped (a checkpoint without train_done.json), changed (trained with other settings than the
    config's now, e.g. another es_split) or done."""
    if not checkpoint(cfg).exists():
        return "none"
    if not done_marker(cfg).exists():
        return "stopped"
    saved = model_dir(cfg) / "train_config.json"
    if saved.exists() and json.loads(saved.read_text()) != json.loads(json.dumps(train_settings(cfg), default=str)):
        return "changed"
    return "done"


def guard_settings(path, settings, force, what):
    """Refuse to mix outputs made with different settings: settings are saved next to the outputs, and a
    later call with different ones stops unless force is set."""
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != settings and not force:
        sys.exit(f"{path.parent} holds {what} made with different settings. Use a new output_dir in a new "
                 "config, or --force to replace them.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=1, default=str))
