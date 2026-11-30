"""Generation-specific helpers: config loading, run directories, locating images."""

import sys
from pathlib import Path

from camawaremoe.utils.config import load_config
from camawaremoe.utils.paths import resolve_data_path

DEFAULT_CONFIG = "configs/generate/schnell_i2i.yaml"


def load_generation_config(path=None):
    """A FLUX img2img config (mode: img2img). GAN configs run with generation.gan instead."""
    cfg = load_config(path or DEFAULT_CONFIG)
    if cfg.get("mode") != "img2img":
        sys.exit(f"{path or DEFAULT_CONFIG}: generation needs mode img2img, not {cfg.get('mode')!r} "
                 "(GAN configs run with generation.gan)")
    return cfg


def run_dir(cfg, pilot):
    """Output folder: <data root>/<output_dir>, with pilot runs in a pilot/ subfolder."""
    base = resolve_data_path(cfg["output_dir"])
    return base / "pilot" if pilot else base


def locate(out, row):
    """Where a manifest row's image is: ('images'|'rejected', path), or (None, None) if absent.

    The filter moves non-kept images from images/<class>/ to rejected/<class>/.
    """
    rel = Path(row["image_path"])
    for where, path in (("images", out / rel), ("rejected", out / "rejected" / Path(*rel.parts[1:]))):
        if path.exists():
            return where, path
    return None, None


def sources_dir(cfg):
    """Prepared img2img source images and sources.jsonl: <data root>/<output_dir>/sources.

    Shared by the pilot and the full run of a config, so both draw from the same pool.
    """
    return resolve_data_path(cfg["output_dir"]) / "sources"
