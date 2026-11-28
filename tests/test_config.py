from pathlib import Path

import pytest
import yaml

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


def test_pieces_are_loaded_by_name(tmp_path):
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "synth_i2i_v1", "train": "finetune_short",
                                           "eval": ["vizwiz_cls"], "seeds": [1, 2]}))
    assert cfg["experiment"] == "exp" and cfg["seeds"] == [1, 2]
    assert cfg["model"]["name"] == "resnet50" and cfg["model"]["optimizer"]["weight_decay"] == 1.0e-4
    assert cfg["data"]["name"] == "synth_i2i_v1" and cfg["train"]["name"] == "finetune_short"
    assert [d["name"] for d in cfg["eval"]] == ["vizwiz_cls"]


def test_mistakes_are_explained(tmp_path):
    with pytest.raises(ValueError, match="needs 'data'"):
        load_experiment(write(tmp_path, {"model": "resnet50", "train": "finetune_short"}))
    with pytest.raises(FileNotFoundError, match="Available in configs/model/: .*resnet50"):
        load_experiment(write(tmp_path, {"model": "resnet5", "train": "none"}))


def test_degradation_pieces_are_loaded_by_name(tmp_path):
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "synth_i2i_v1", "train": "finetune_degraded"}))
    assert cfg["train"]["camera_sim"]["name"] == "phone_v2" and "iso" in cfg["train"]["camera_sim"]
    assert cfg["train"]["corruptions"]["name"] == "vizwiz_v1" and cfg["train"]["corruptions"]["rotation"]["p"] > 0


def test_mix_parts_are_loaded_by_name(tmp_path):
    cfg = load_experiment(write(tmp_path, {"model": "resnet50", "data": "synth_i2i_es", "train": "finetune_camsim"}))
    assert [p["name"] for p in cfg["data"]["parts"]] == ["synth_i2i_v1", "es_val_train"]
    assert cfg["data"]["parts"][1]["kind"] == "imagenet_es" and "loss_classes" not in cfg["data"]

