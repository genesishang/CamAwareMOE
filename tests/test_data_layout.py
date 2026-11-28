"""data/ ships a README in each folder the configs point at, so it's clear where data comes from."""

from pathlib import Path

import yaml

from camawaremoe.utils.paths import REPO_ROOT

DATA = REPO_ROOT / "data"


def configs(folder):
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted((REPO_ROOT / "configs" / folder).glob("*.yaml"))}


def top_folder(rel):
    return Path(rel).parts[0]


def test_every_data_folder_the_configs_use_has_a_readme():
    used = {"runs", "runs_quick"}
    used |= {top_folder(c["output_dir"]) for c in configs("generate").values()}
    for c in configs("data").values():
        used |= {top_folder(r) for r in c.get("runs", [])}
        used |= {top_folder(c[k]) for k in ("images", "root") if k in c}
    for folder in sorted(used):
        assert (DATA / folder / "README.md").exists(), f"data/{folder}/README.md is missing"


def test_synthetic_readme_lists_every_generation_run():
    readme = (DATA / "synthetic" / "README.md").read_text()
    for name, c in configs("generate").items():
        run = Path(c["output_dir"]).name
        assert f"`{run}/`" in readme, f"data/synthetic/README.md doesn't list {run} (configs/generate/{name}.yaml)"


def test_only_readmes_and_the_es_settings_are_in_git():
    import subprocess

    tracked = subprocess.run(["git", "ls-files", "data"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.split()
    allowed = [p for p in tracked if p.endswith("README.md") or p.startswith("data/imagenet_es/settings/")]
    assert tracked == allowed, set(tracked) - set(allowed)
