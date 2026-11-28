"""Build one CSV per dataset listing every image with its label, scene, split role and settings.

Every later script reads these CSVs, so nobody re-derives splits or settings separately.

    python build_index.py

Outputs (paths in config.py):
  imagenet_es.csv  path, split (es-val/es-test), capture (manual/auto), light, param_k, wnid,
                   label, scene_id, ref_path, role (train/tune/test), has_settings, iso, shutter,
                   aperture
  tiny_imagenet.csv  path, wnid, label, role (train/tune), has_settings (always False)
  classes.txt      the 200 wnids in label order
"""
import random
from collections import defaultdict

import pandas as pd

import config as C
from meta import settings_for_param


def load_classes():
    wnids = sorted(l.strip() for l in open(C.TINY_IMAGENET_ROOT / "wnids.txt") if l.strip())
    assert len(wnids) == 200, f"expected 200 Tiny-ImageNet classes, found {len(wnids)}"
    return wnids


def index_imagenet_es(label_of):
    rows = []
    for split in ["es-val", "es-test"]:
        sdir = C.IMAGENET_ES_ROOT / split
        # The clean reference image of each scene, matched by filename (= scene id).
        refs = {p.name: p for p in (sdir / C.REF_DIR[split]).rglob("*") if p.suffix.lower() in C.IMG_EXT}
        if not refs:
            print(f"WARNING: no reference images found under {sdir / C.REF_DIR[split]}")
        for folder, capture in [("param_control", "manual"), ("auto_exposure", "auto")]:
            cdir = sdir / folder
            if not cdir.exists():
                print(f"WARNING: {cdir} not found, skipping")
                continue
            for p in cdir.rglob("*"):
                if p.suffix.lower() not in C.IMG_EXT:
                    continue
                # .../<light>/param_<k>/<wnid>/<scene filename>
                light, param, wnid, fname = p.relative_to(cdir).parts[-4:]
                k = int(param.split("_")[1])
                row = dict(path=str(p), split=split, capture=capture, light=light, param_k=k,
                           wnid=wnid, label=label_of[wnid], scene_id=fname,
                           ref_path=str(refs.get(fname, "")),
                           has_settings=capture == "manual", iso=None, shutter=None, aperture=None)
                if capture == "manual":  # auto-exposure settings were never released
                    row["iso"], row["shutter"], row["aperture"] = settings_for_param(split, k)
                rows.append(row)
    df = pd.DataFrame(rows)

    # Split validation scenes by scene, never by photo: N_TUNE per class go to tuning.
    rng = random.Random(C.SEED)
    scenes = defaultdict(set)
    for wnid, sid in df.loc[df.split == "es-val", ["wnid", "scene_id"]].itertuples(index=False):
        scenes[wnid].add(sid)
    tune = set()
    for wnid in sorted(scenes):
        tune.update(rng.sample(sorted(scenes[wnid]), C.N_TUNE_SCENES_PER_CLASS))
    df["role"] = "test"
    val = df.split == "es-val"
    df.loc[val, "role"] = df.loc[val, "scene_id"].map(lambda s: "tune" if s in tune else "train")
    return df


def index_tiny(label_of):
    rng = random.Random(C.SEED)
    rows, empty = [], []
    for wnid in sorted(label_of):
        # Only the training set: ImageNet-ES scenes come from Tiny-ImageNet's validation split.
        files = sorted((C.TINY_IMAGENET_ROOT / "train" / wnid / "images").glob("*"))
        files = [f for f in files if f.suffix.lower() in C.IMG_EXT]
        if not files:
            empty.append(wnid)
            continue
        tune = set(rng.sample(range(len(files)), min(C.N_TINY_TUNE_PER_CLASS, max(1, len(files) // 10))))
        for i, f in enumerate(files):
            rows.append(dict(path=str(f), wnid=wnid, label=label_of[wnid],
                             role="tune" if i in tune else "train", has_settings=False))
    if empty:
        print(f"WARNING: {len(empty)} classes have no Tiny-ImageNet training images (e.g. {empty[0]})")
    return pd.DataFrame(rows)


def main():
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    wnids = load_classes()
    label_of = {w: i for i, w in enumerate(wnids)}
    C.CLASSES_FILE.write_text("\n".join(wnids) + "\n")

    es = index_imagenet_es(label_of)
    es.to_csv(C.ES_INDEX, index=False)
    tiny = index_tiny(label_of)
    tiny.to_csv(C.TINY_INDEX, index=False)

    # Summary and sanity checks.
    print("ImageNet-ES photos by role and capture type:")
    print(es.groupby(["role", "capture"]).size().unstack(fill_value=0))
    print("Scenes per role:", es.groupby("role").scene_id.nunique().to_dict())
    missing_ref = (es.ref_path == "").sum()
    print(f"Photos without a matched reference image: {missing_ref}")
    leak = set(es[es.role == "train"].scene_id) & set(es[es.role != "train"].scene_id)
    assert not leak, f"{len(leak)} scenes appear in train and tune/test"
    # No Tiny-ImageNet overlap check is needed: ImageNet-ES scenes are ImageNet-2012 *validation*
    # images (ILSVRC2012_val_*), while Tiny-ImageNet's training set comes from ImageNet's training set.
    print("Tiny-ImageNet images by role:", tiny.role.value_counts().to_dict())
    print(f"Wrote {C.ES_INDEX}, {C.TINY_INDEX}, {C.CLASSES_FILE}")


if __name__ == "__main__":
    main()
