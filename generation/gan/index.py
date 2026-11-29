"""Step 1: the image lists every later GAN step reads, in <output_dir>/index/.

    python -m generation.gan.index --config configs/generate/gan_es.yaml

tiny.jsonl (both modes)
    Tiny ImageNet train images, the clean inputs: path, wnid, label (our class, or None), role.
    role tune (tiny_tune_frac, by hash) is held out of GAN training. Only the train split is used:
    ImageNet-ES re-shoots Tiny ImageNet *val* photos, so the two never share a photo.

es_pairs.jsonl (gan_es)
    Every ImageNet-ES es-val photo (param_control and auto_exposure) with its source photo's clean
    original (ref_path) and camera values. role is train, or tune for the source photos that
    configs/data/<split_like>.yaml holds out for validation (same hash, so the classifier and the GAN
    agree). Source photos es-test also has are left out entirely, as es_val_train does, so es-test
    stays unseen. es-test itself is never read except for that list.

vizwiz_pool.jsonl, vizwiz_excluded.jsonl (cyclegan)
    VizWiz photos for the VizWiz side: every VizWiz-Classification test photo is removed by name, and
    so is any photo whose dHash matches one (as generation.sources does for img2img), so test photos
    never shape the generator. role tune (tune_frac) is held out: the realism probe's real side.

Paths are stored relative to the data root. Re-running rewrites the lists; roles come from hashes,
so they don't change.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from camawaremoe.data import imagenet_es, tiny_imagenet
from camawaremoe.data.datasets import es_test_photos, split_of
from camawaremoe.utils.config import load_data
from camawaremoe.utils.io import write_jsonl
from camawaremoe.utils.paths import resolve_data_path
from generation.sources import _hash_one, hex_to_bits, nearest, parallel_map, test_image_names

from .common import data_path, index_dir, load_gan_config

IMAGE_EXT = (".jpg", ".jpeg", ".png")


def tiny_rows(cfg):
    root = resolve_data_path(cfg["data"]["tiny_imagenet"])
    rows = tiny_imagenet.scan(root, splits=("train",))
    if not rows:
        sys.exit(f"No Tiny ImageNet train images in {root}: run scripts/download_tiny_imagenet.sh first.")
    frac = cfg["data"]["tiny_tune_frac"]
    return [{"path": data_path(root / r["path"]), "wnid": r["wnid"], "label": r["label"],
             "role": "tune" if split_of(f"tiny:{Path(r['path']).stem}", frac, 0.0) != "train" else "train"}
            for r in rows]


def es_pair_rows(cfg):
    root = resolve_data_path(cfg["data"]["imagenet_es"])
    rows = imagenet_es.scan(root, splits=("es-val",))
    if not rows:
        sys.exit(f"No ImageNet-ES es-val images in {root}: run scripts/download_imagenet_es.sh first.")
    try:
        in_test = es_test_photos(root)
    except FileNotFoundError as e:
        sys.exit(str(e))
    split_cfg = load_data(cfg["data"]["split_like"])
    val_frac, test_frac = split_cfg.get("val_frac", 0.1), split_cfg.get("test_frac", 0.0)
    refs = {r["source_image"]: r["path"] for r in rows if r["mode"] == "reference"}
    out, no_ref, in_es_test = [], 0, 0
    for r in rows:
        if r["mode"] == "reference":
            continue
        if r["source_image"] in in_test:
            in_es_test += 1
            continue
        if r["source_image"] not in refs:
            no_ref += 1
            continue
        role = "train" if split_of(f"es:{r['source_image']}", val_frac, test_frac) == "train" else "tune"
        out.append({"path": data_path(root / r["path"]), "ref_path": data_path(root / refs[r["source_image"]]),
                    "source_image": r["source_image"], "wnid": r["wnid"], "mode": r["mode"], "light": r["light"],
                    "param": r["param"], "iso": r["iso"], "shutter_s": r["shutter_s"], "aperture": r["aperture"],
                    "role": role})
    print(f"ImageNet-ES es-val: {len(out)} photos paired with their originals; left out {in_es_test} of source "
          f"photos es-test also has, and {no_ref} without an original on disk.")
    return out


def vizwiz_rows(cfg, workers):
    vcfg = cfg["data"]["vizwiz"]
    image_dirs = {split: resolve_data_path(rel) for split, rel in vcfg["image_dirs"].items()}
    found = sorted(p for d in image_dirs.values() if d.exists() for p in d.rglob("*")
                   if p.suffix.lower() in IMAGE_EXT)
    if not found:
        sys.exit(f"No VizWiz images under {sorted(str(d) for d in image_dirs.values())}: "
                 "run scripts/download_vizwiz.sh first.")
    list_path = resolve_data_path(vcfg["exclude_list"])
    if not list_path.exists():
        sys.exit(f"VizWiz-Classification annotations not found: {list_path}. They're needed to keep test photos "
                 "out of GAN training: run scripts/download_vizwiz.sh.")
    names = test_image_names(json.loads(list_path.read_text()))

    excluded, candidates = [], []
    for p in found:
        if p.name in names:
            excluded.append({"name": p.name, "reason": "VizWiz-Classification test image"})
        else:
            candidates.append(p)
    test_paths = [p for p in found if p.name in names]
    if len(test_paths) < len(names):
        print(f"WARNING: only {len(test_paths)} of the {len(names)} VizWiz-Classification images are on disk, so "
              "only those are checked for look-alikes (all are still removed by name).")
    hashes = parallel_map(_hash_one, candidates, "Hashing VizWiz", workers)
    ref = parallel_map(_hash_one, test_paths, "Hashing VizWiz-Classification", workers) if test_paths else []
    ref_ok = [(p, h) for p, (h, _, flat, err) in zip(test_paths, ref, strict=True) if not err and not flat]
    ok = [(p, h, flat) for p, (h, _, flat, err) in zip(candidates, hashes, strict=True) if not err]
    excluded += [{"name": p.name, "reason": f"unreadable: {err}"}
                 for p, (_, _, _, err) in zip(candidates, hashes, strict=True) if err]
    if ok and ref_ok:
        idx, dist = nearest(np.stack([hex_to_bits(h) for _, h, _ in ok]), np.stack([hex_to_bits(h) for _, h in ref_ok]))
    else:
        idx = dist = np.full(len(ok), 64)
    rows = []
    for (p, _, flat), i, d in zip(ok, idx, dist, strict=True):
        if not flat and d <= vcfg["exclude_hamming"]:
            excluded.append({"name": p.name, "reason": "looks like a test image", "test_image": ref_ok[i][0].name,
                             "hamming": int(d)})
            continue
        role = "tune" if split_of(f"vizwiz:{p.name}", vcfg["tune_frac"], 0.0) != "train" else "train"
        rows.append({"path": data_path(p), "role": role})
    by_reason = {}
    for e in excluded:
        key = e["reason"].split(":")[0]
        by_reason[key] = by_reason.get(key, 0) + 1
    print(f"VizWiz: {len(found)} images, {len(rows)} kept; removed " +
          (", ".join(f"{n} {k}" for k, n in sorted(by_reason.items())) or "none"))
    return rows, excluded


def summary(name, rows):
    roles = {}
    for r in rows:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    print(f"  {name}: {len(rows)} rows ({', '.join(f'{n} {k}' for k, n in sorted(roles.items()))})")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es.yaml)")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    out = index_dir(cfg)
    lists = {"tiny": tiny_rows(cfg)}
    if cfg["mode"] == "gan_es":
        lists["es_pairs"] = es_pair_rows(cfg)
    else:
        lists["vizwiz_pool"], excluded = vizwiz_rows(cfg, args.workers)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in lists.items():
        write_jsonl(out / f"{name}.jsonl", rows)
    if cfg["mode"] == "cyclegan":
        write_jsonl(out / "vizwiz_excluded.jsonl", excluded)
    print(f"Wrote {out}:")
    for name, rows in lists.items():
        summary(name, rows)
    ours = sum(r["label"] is not None for r in lists["tiny"])
    print(f"  {ours} Tiny ImageNet images are of our classes (the ones generate turns into training images).")


if __name__ == "__main__":
    main()
