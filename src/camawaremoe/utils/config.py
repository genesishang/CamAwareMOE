"""Load YAML configs from configs/."""

import yaml

from .paths import resolve_repo_path


def load_config(path):
    """Load a YAML config; relative paths are taken relative to the repo root."""
    with open(resolve_repo_path(path)) as f:
        return yaml.safe_load(f)
