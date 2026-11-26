import pytest

from camawaremoe.generation.common import load_generation_config


@pytest.fixture
def gen_cfg(tmp_path):
    """The default generation config, writing into a temporary folder."""
    cfg = load_generation_config()
    cfg["output_dir"] = str(tmp_path / "synthetic")
    return cfg
