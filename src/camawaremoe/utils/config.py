"""Load YAML configs from configs/.

Generation steps take one config file (configs/generate/*.yaml). Training takes an experiment
(configs/experiments/*.yaml), which names its pieces by file:

    model: resnet50                        # configs/model/resnet50.yaml
    data: synth_i2i_v1                     # configs/data/synth_i2i_v1.yaml: training data
    train: finetune_short                  # configs/train/finetune_short.yaml
                                           #   (may name camera_sim: configs/sim/, corruptions: configs/corrupt/)
    eval: [vizwiz_cls, imagenet_es_test]   # configs/data/...: test sets to score on
    seeds: [0, 1, 2]

To change a setting, copy the piece under a new name: configs are never edited after a run.
"""

import yaml

from .paths import resolve_repo_path


def load_config(path):
    """Load a YAML config; relative paths are taken relative to the repo root."""
    with open(resolve_repo_path(path)) as f:
        return yaml.safe_load(f)


def load_piece(folder, name):
    """configs/<folder>/<name>.yaml, with its file name kept as "name" (unless it sets one)."""
    path = resolve_repo_path(f"configs/{folder}/{name}.yaml")
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in path.parent.glob("*.yaml")))
        raise FileNotFoundError(f"No config {path}. Available in configs/{folder}/: {available}")
    return {"name": name, **load_config(path)}


def load_experiment(path):
    """An experiment with its model, data, train and eval pieces loaded."""
    path = resolve_repo_path(path)
    exp = load_config(path)
    train = load_piece("train", exp["train"])
    for key, folder in (("camera_sim", "sim"), ("corruptions", "corrupt")):   # degradation pieces, by name
        if isinstance(train.get(key), str):
            train[key] = load_piece(folder, train[key])
    if train["epochs"] > 0 and not exp.get("data"):
        raise ValueError(f"{path}: training needs 'data'")
    return {
        "experiment": path.stem,
        "seeds": exp.get("seeds", [0]),
        "model": load_piece("model", exp["model"]),
        "train": train,
        "data": load_data(exp["data"]) if exp.get("data") else None,
        "eval": [load_data(name) for name in exp.get("eval", [])],
    }


def load_data(name):
    """configs/data/<name>.yaml; a kind: mix config gets its parts loaded by name too."""
    cfg = load_piece("data", name)
    if cfg.get("kind") == "mix":
        cfg["parts"] = [load_data(part) if isinstance(part, str) else part for part in cfg["parts"]]
    return cfg
