"""ImageNet-ES (Baek et al., CVPR 2024): Tiny ImageNet photos re-shot with a real camera.

1,000 Tiny ImageNet validation photos per split (5 per class, 200 classes) were shown on a screen
and photographed under 2 lightings (l1, l5) with automatic exposure (5 shots) or set camera
parameters (64 settings in es-val, 27 in es-test). The originals are in a reference folder. Only
the 55 classes that are also ours get a label; the rest have label None.

param_control images also get their camera values, read from the settings tables copied from the
ImageNet-ES repo. They sit next to the images, in <data root>/imagenet_es/settings/ (in git, with
the rest of data/ ignored; download_imagenet_es.sh copies them there for a data root elsewhere),
falling back to the repo's data/imagenet_es/settings/: iso, shutter_s, aperture (f-number), and
log2_exposure = log2(shutter_s * iso / aperture**2), which grows with image brightness. es-val
and es-test use different grids, so no es-test setting appears in es-val. auto_exposure and
reference images have None for all four.

es-test is for final evaluation only, like VizWiz-Classification. Get the data with
scripts/download_imagenet_es.sh; this prints a summary of what's on disk:

    python -m camawaremoe.data.imagenet_es
"""

import argparse
import csv
import math
import re
from collections import Counter
from functools import cache
from pathlib import Path

from ..classes import load_classes, wordnet_index
from ..utils.paths import REPO_ROOT, resolve_data_path

DEFAULT_ROOT = "imagenet_es"
SPLITS = ("es-val", "es-test")
REFERENCE_DIRS = {"es-val": "sampled_tin_no_resize", "es-test": "sampled_tin_no_resize2"}
_PARAM = re.compile(r"param_(\d+)$")
SETTINGS_FILES = {"es-val": "grid-options-4x4x4.csv", "es-test": "grid-options-3x3x3.csv"}
REPO_SETTINGS = REPO_ROOT / "data" / DEFAULT_ROOT / "settings"   # the copy in git


def settings_dir(root=None):
    """Where the settings tables are: next to the images (<root>/settings), else the repo's copy."""
    here = resolve_data_path(root or DEFAULT_ROOT) / "settings"
    for folder in (here, REPO_SETTINGS):
        if all((folder / name).exists() for name in SETTINGS_FILES.values()):
            return folder
    raise FileNotFoundError(f"ImageNet-ES settings tables ({', '.join(SETTINGS_FILES.values())}) not found in {here} "
                            f"or {REPO_SETTINGS}: restore data/imagenet_es/settings/ from git.")
NO_CAMERA = {"iso": None, "shutter_s": None, "aperture": None, "log2_exposure": None}


def _shutter_seconds(text):
    """'1/60' -> 0.0167; '0"4' (camera notation) -> 0.4; '2"' -> 2.0."""
    if "/" in text:
        num, den = text.split("/")
        return float(num) / float(den)
    whole, _, frac = text.partition('"')
    return float(f"{whole}.{frac}" if frac else whole)


def camera_settings(split, root=None):
    """{param number: {iso, shutter_s, aperture, log2_exposure}} for a split's param_control grid."""
    return _read_settings(str(settings_dir(root) / SETTINGS_FILES[split]))


@cache
def _read_settings(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            iso, shutter, aperture = int(row["iso"]), _shutter_seconds(row["ss"]), float(row["aperture"].lstrip("f"))
            out[int(float(row["idx"]))] = {"iso": iso, "shutter_s": shutter, "aperture": aperture,
                                           "log2_exposure": math.log2(shutter * iso / aperture ** 2)}
    return out


def parse(rel, root=None):
    """One image's fields from its path relative to the ImageNet-ES root, or None if not an image.

    es-val/param_control/l1/param_20/n02843684/ILSVRC2012_val_00026344.JPEG
    es-val/sampled_tin_no_resize/n02843684/ILSVRC2012_val_00026344.JPEG     (reference)
    """
    parts = Path(rel).parts
    if not parts or not parts[-1].endswith(".JPEG") or parts[0] not in SPLITS:
        return None
    split, wnid, name = parts[0], parts[-2], parts[-1]
    if len(parts) == 4 and parts[1] == REFERENCE_DIRS[split]:
        mode, light, param = "reference", None, None
    elif len(parts) == 6 and parts[1] in ("auto_exposure", "param_control") and _PARAM.match(parts[3]):
        mode, light, param = parts[1], parts[2], int(_PARAM.match(parts[3]).group(1))
    else:
        return None
    camera = NO_CAMERA
    if mode == "param_control":
        grid = camera_settings(split, root)
        if param not in grid:
            raise ValueError(f"{rel}: param_{param} isn't in the {split} settings table ({len(grid)} settings)")
        camera = grid[param]
    return {"path": str(Path(rel)), "split": split, "mode": mode, "light": light, "param": param,
            "wnid": wnid, "source_image": Path(name).stem, **camera}


def scan(root=None, splits=SPLITS, ours_only=False):
    """Every ImageNet-ES image on disk as a row: path (relative to root), split, mode, light, param,
    wnid, source_image, the camera values (iso, shutter_s, aperture, log2_exposure; None unless
    param_control), label (index in our 200 classes, or None) and class (our name, or None)."""
    root = resolve_data_path(root or DEFAULT_ROOT)
    index = wordnet_index()
    names = [c["name"] for c in load_classes()]
    rows = []
    for split in splits:
        for path in sorted((root / split).rglob("*.JPEG")):
            row = parse(path.relative_to(root), root)
            if row is None:
                continue
            label = index.get(row["wnid"])
            if ours_only and label is None:
                continue
            rows.append({**row, "label": label, "class": names[label] if label is not None else None})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", help=f"ImageNet-ES folder (default: <data root>/{DEFAULT_ROOT})")
    args = p.parse_args()

    rows = scan(args.root)
    if not rows:
        raise SystemExit("No ImageNet-ES images found. Run scripts/download_imagenet_es.sh first.")
    ours = [r for r in rows if r["label"] is not None]
    print(f"{len(rows)} images, {len({r['wnid'] for r in rows})} classes; "
          f"{len(ours)} images in {len({r['label'] for r in ours})} of our classes")
    counts = Counter((r["split"], r["mode"], r["light"]) for r in rows)
    for (split, mode, light), n in sorted(counts.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "")):
        params = {r["param"] for r in rows if (r["split"], r["mode"], r["light"]) == (split, mode, light)}
        detail = f", {len(params)} settings" if light else ""
        print(f"  {split:8s} {mode:14s} {light or '':3s} {n:7d} images{detail}")


if __name__ == "__main__":
    main()
