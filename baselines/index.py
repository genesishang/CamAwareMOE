"""The fixed splits every baseline reads, in <data root>/baselines/index/. Run once after downloading.

    python -m baselines.index                                # ImageNet-ES in <data root>/imagenet_es
    python -m baselines.index --es-root imagenet_es_256      # the 256 px copies (download_imagenet_es_256.py)

Writes:
  imagenet_es.csv    every ImageNet-ES photo: path, split, capture (manual/auto), light, param_k, wnid, label,
                     scene_id, ref_path (the scene's clean original), role (train/tune/test), has_settings,
                     iso, shutter, aperture (manual photos only: auto-exposure settings were never released)
  tiny_imagenet.csv  Tiny ImageNet train folder: path, wnid, label, role (train/tune), has_settings (False)
  classes.txt        the 200 Tiny ImageNet wnids in label order
  vizwiz_test.csv    VizWiz-Classification photos with at least one Tiny class: path, name, labels ("3;17",
                     Tiny ids), label (the first), flags ("BLR|FRM", "none" or "unknown"). Written when
                     VizWiz's annotations are on disk; test only.

The splits are the team's (Genesis's camera-moe/build_index.py: same seed, same draws), so they match the
runs in results/mobilenet_baselines/. es-val: 5 scenes per class, 4 train + 1 tune, split by scene, never by
photo. es-test: test. Tiny ImageNet: its train folder only, 450 train + 50 tune per class (its val folder
is never used: ImageNet-ES re-shoots those photos). One change from the team's index: es-val photos of a
scene es-test also has are left out, as configs/data/es_val_train.yaml does, so nothing trained or tuned
on is ever tested on. Paths are stored relative to the data root.
"""

import argparse
import json
import random
import sys
from collections import defaultdict

import pandas as pd

from camawaremoe.data.imagenet_es import REFERENCE_DIRS, camera_settings
from camawaremoe.utils.paths import resolve_data_path

from .classes import TINY_IN_1K, TINY_WNIDS
from .common import IMAGE_EXT, index_dir, stored_path

SEED = 0
TUNE_SCENES_PER_CLASS = 1
TINY_TUNE_PER_CLASS = 50
ES_TEST_SCENES = 1000
VIZWIZ_FLAGS = ["BLR", "DRK", "BRT", "FRM", "OBS", "ROT", "OTH", "NON"]
LABEL = {w: i for i, w in enumerate(TINY_WNIDS)}


def es_test_scenes(es_root):
    """Scene names of es-test (from its originals), so es-val can leave them out. Refuses unless the
    whole list is there: with it missing, nothing would be left out and test scenes would be trained on."""
    folder = es_root / "es-test" / REFERENCE_DIRS["es-test"]
    names = {p.name for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT} if folder.exists() else set()
    if len(names) < ES_TEST_SCENES and not (es_root / "es-test" / ".complete").exists():
        sys.exit(f"Only {len(names)} of es-test's {ES_TEST_SCENES} originals are in {folder}. They're needed to keep "
                 "test scenes out of training: finish the ImageNet-ES download first.")
    return names


def index_imagenet_es(es_root):
    settings = {split: camera_settings(split) for split in REFERENCE_DIRS}
    rows = []
    for split, ref_dir in REFERENCE_DIRS.items():
        sdir = es_root / split
        refs = {p.name: p for p in (sdir / ref_dir).rglob("*") if p.suffix.lower() in IMAGE_EXT}
        if not refs:
            print(f"WARNING: no clean originals under {sdir / ref_dir}")
        for folder, capture in [("param_control", "manual"), ("auto_exposure", "auto")]:
            cdir = sdir / folder
            if not cdir.exists():
                print(f"WARNING: {cdir} not found, skipping")
                continue
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() not in IMAGE_EXT:
                    continue
                light, param, wnid, fname = p.relative_to(cdir).parts[-4:]
                k = int(param.split("_")[1])
                cam = settings[split][k] if capture == "manual" else None
                rows.append(dict(path=stored_path(p), split=split, capture=capture, light=light, param_k=k,
                                 wnid=wnid, label=LABEL[wnid], scene_id=fname,
                                 ref_path=stored_path(refs[fname]) if fname in refs else "",
                                 has_settings=capture == "manual",
                                 iso=cam["iso"] if cam else None, shutter=cam["shutter_s"] if cam else None,
                                 aperture=cam["aperture"] if cam else None))
    if not rows:
        sys.exit(f"No ImageNet-ES photos under {es_root}: run scripts/download_imagenet_es.sh first.")
    df = pd.DataFrame(rows)

    # Tune scenes: N per class, drawn exactly as the team's index does (one generator over sorted classes).
    rng = random.Random(SEED)
    scenes = defaultdict(set)
    for wnid, sid in df.loc[df.split == "es-val", ["wnid", "scene_id"]].itertuples(index=False):
        scenes[wnid].add(sid)
    tune = set()
    for wnid in sorted(scenes):
        tune.update(rng.sample(sorted(scenes[wnid]), TUNE_SCENES_PER_CLASS))
    df["role"] = "test"
    val = df.split == "es-val"
    df.loc[val, "role"] = df.loc[val, "scene_id"].map(lambda s: "tune" if s in tune else "train")

    # Then drop es-val photos of scenes es-test also has (the roles of everything else stay the team's).
    in_test = es_test_scenes(es_root)
    leak = val & df.scene_id.isin(in_test)
    if leak.any():
        print(f"Left out {leak.sum()} es-val photos of {df.loc[leak, 'scene_id'].nunique()} scenes es-test also has.")
    return df[~leak].reset_index(drop=True)


def index_tiny(tiny_root):
    rng = random.Random(SEED)
    rows, empty = [], []
    for wnid in TINY_WNIDS:
        files = sorted(p for p in (tiny_root / "train" / wnid / "images").glob("*") if p.suffix.lower() in IMAGE_EXT)
        if not files:
            empty.append(wnid)
            continue
        tune = set(rng.sample(range(len(files)), min(TINY_TUNE_PER_CLASS, max(1, len(files) // 10))))
        rows += [dict(path=stored_path(f), wnid=wnid, label=LABEL[wnid], role="tune" if i in tune else "train",
                      has_settings=False) for i, f in enumerate(files)]
    if len(empty) == len(TINY_WNIDS):
        sys.exit(f"No Tiny ImageNet images under {tiny_root}/train: run scripts/download_tiny_imagenet.sh first.")
    if empty:
        print(f"WARNING: {len(empty)} classes have no Tiny ImageNet training images (e.g. {empty[0]})")
    return pd.DataFrame(rows)


def index_vizwiz(vizwiz_root):
    """VizWiz-Classification photos with at least one Tiny class, or None without the annotations."""
    gt_path = vizwiz_root / "classification" / "ground_truth.json"
    if not gt_path.exists():
        return None
    to_tiny = {k: i for i, k in enumerate(TINY_IN_1K)}
    rows = []
    for name, v in sorted(json.loads(gt_path.read_text()).items()):
        labels = sorted({to_tiny[x] for x in v["labels"] if x in to_tiny})
        if not labels:
            continue
        f = v.get("flaws")
        if f is None:
            flags = "unknown"
        else:
            flags = "|".join(k for k in VIZWIZ_FLAGS if k != "NON" and f.get(k)) or "none"
        rows.append(dict(path=stored_path(vizwiz_root / "images" / name.split("_")[1] / name), name=name,
                         labels=";".join(map(str, labels)), label=labels[0], flags=flags))
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--es-root", default="imagenet_es", help="ImageNet-ES folder (relative to the data root)")
    p.add_argument("--tiny-root", default="tiny_imagenet")
    p.add_argument("--vizwiz-root", default="vizwiz")
    p.add_argument("--out", help="index folder (default: <data root>/baselines/index)")
    args = p.parse_args(argv)

    out = index_dir(args.out)
    es = index_imagenet_es(resolve_data_path(args.es_root))
    tiny = index_tiny(resolve_data_path(args.tiny_root))
    vizwiz = index_vizwiz(resolve_data_path(args.vizwiz_root))
    for scene_role in ("tune", "test"):
        leak = set(es[es.role == "train"].scene_id) & set(es[es.role == scene_role].scene_id)
        assert not leak, f"{len(leak)} scenes are both train and {scene_role}"

    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(TINY_WNIDS) + "\n")
    es.to_csv(out / "imagenet_es.csv", index=False)
    tiny.to_csv(out / "tiny_imagenet.csv", index=False)
    print("ImageNet-ES photos by role and capture:")
    print(es.groupby(["role", "capture"]).size().unstack(fill_value=0).to_string())
    print("Scenes per role:", es.groupby("role").scene_id.nunique().to_dict())
    print(f"Photos without a clean original: {(es.ref_path == '').sum()}")
    print("Tiny ImageNet images by role:", tiny.role.value_counts().to_dict())
    if vizwiz is None:
        print("VizWiz-Classification annotations not found: no vizwiz_test.csv (run scripts/download_vizwiz.sh).")
    else:
        vizwiz.to_csv(out / "vizwiz_test.csv", index=False)
        missing = sum(not resolve_data_path(x).exists() for x in vizwiz.path)
        print(f"VizWiz-Classification: {len(vizwiz)} photos with a Tiny class"
              + (f" ({missing} not on disk yet)" if missing else ""))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
