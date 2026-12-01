from pathlib import Path

import pytest
import yaml

from camawaremoe.utils import config
from camawaremoe.utils.config import load_experiment
from camawaremoe.utils.paths import REPO_ROOT


def write(tmp_path, exp):
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_every_shipped_experiment_loads():
    for path in sorted(Path(REPO_ROOT, "configs/experiments").glob("*.yaml")):
        cfg = load_experiment(path)
        assert cfg["model"]["name"] and cfg["eval"], path.name


@pytest.fixture
def piece(tmp_path, monkeypatch):
    """piece(folder, name, cfg) writes configs/<folder>/<name>.yaml under tmp_path, found as if it were in the repo."""
    real = config.resolve_repo_path

    def resolve(path):
        local = tmp_path / path
        return local if str(path).startswith("configs/") and local.exists() else real(path)

    monkeypatch.setattr(config, "resolve_repo_path", resolve)

    def write_piece(folder, name, cfg):
        (tmp_path / "configs" / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / "configs" / folder / f"{name}.yaml").write_text(yaml.safe_dump(cfg))

    return write_piece


RECIPE = {"epochs": 1, "warmup_epochs": 0, "label_smoothing": 0.1, "num_workers": 0}
SYNTH = {"kind": "synthetic", "runs": ["synthetic/fake"], "breakdowns": ["origin"]}


def test_pieces_are_loaded_by_name(tmp_path, piece):
    piece("train", "short", RECIPE)
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "es_val_train", "train": "short",
                                           "eval": ["vizwiz_cls"], "seeds": [1, 2]}))
    assert cfg["experiment"] == "exp" and cfg["seeds"] == [1, 2]
    assert cfg["model"]["name"] == "resnet50" and cfg["model"]["optimizer"]["weight_decay"] == 1.0e-4
    assert cfg["data"]["name"] == "es_val_train" and cfg["train"]["name"] == "short"
    assert [d["name"] for d in cfg["eval"]] == ["vizwiz_cls"]


def test_mistakes_are_explained(tmp_path, piece):
    piece("train", "short", RECIPE)
    with pytest.raises(ValueError, match="needs 'data'"):
        load_experiment(write(tmp_path, {"model": "resnet50", "train": "short"}))
    with pytest.raises(FileNotFoundError, match="Available in configs/model/: .*resnet50"):
        load_experiment(write(tmp_path, {"model": "resnet5", "train": "none"}))


def test_degradation_pieces_are_loaded_by_name(tmp_path, piece):
    piece("train", "degraded", {**RECIPE, "corruptions": "vizwiz_v1", "camera_sim": "phone_v2"})
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "es_val_train", "train": "degraded"}))
    assert cfg["train"]["camera_sim"]["name"] == "phone_v2" and "iso" in cfg["train"]["camera_sim"]
    assert cfg["train"]["corruptions"]["name"] == "vizwiz_v1" and cfg["train"]["corruptions"]["rotation"]["p"] > 0


def test_mix_parts_are_loaded_by_name(tmp_path, piece):
    piece("train", "short", RECIPE)
    piece("data", "fake_synth", SYNTH)
    piece("data", "fake_mix", {"kind": "mix", "parts": ["fake_synth", "es_val_train"], "breakdowns": ["origin"]})
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "fake_mix", "train": "short"}))
    assert [p["name"] for p in cfg["data"]["parts"]] == ["fake_synth", "es_val_train"]
    assert cfg["data"]["parts"][1]["kind"] == "imagenet_es" and "loss_classes" not in cfg["data"]
