"""The 200 VizWiz-Classification classes: the shared label space for every dataset.

Each entry has the ImageNet-1k index (`imagenet_idx`), WordNet id, ImageNet name and
synonyms, plus hand-written fields used by generation: `category`, a disambiguated visual
`detail` with plausible `settings` (the img2img prompts), and a short `clip_label`.

Every dataset (synthetic, ImageNet subset, Tiny ImageNet, VizWiz) must map its labels into
this space. Note Tiny ImageNet's 200 classes are a different set and only partly overlap.
"""

import json
from functools import lru_cache
from pathlib import Path

CLASSES_FILE = Path(__file__).resolve().parent / "class_descriptions.json"


@lru_cache(maxsize=1)
def _load():
    return json.loads(CLASSES_FILE.read_text())


def load_classes():
    """List of the 200 class dicts, in VizWiz annotation order."""
    return [dict(c) for c in _load()]


def imagenet_indices():
    """ImageNet-1k indices of the 200 classes (e.g. to slice a 1000-way classifier's logits)."""
    return [c["imagenet_idx"] for c in _load()]


def class_dir_name(cls):
    """Folder name for a class, e.g. '738_pot'."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in cls["name"]).strip("_")
    return f"{cls['imagenet_idx']:03d}_{safe}"


def wordnet_index():
    """{WordNet id: position in our 200 classes}, e.g. to map Tiny ImageNet or ImageNet-ES folders."""
    return {c["wordnet_id"]: i for i, c in enumerate(_load())}
