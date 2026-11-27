"""Prepare the img2img source pool: real VizWiz photos with their VizWiz-QualityIssues labels.

Sources are the VizWiz images annotated in VizWiz-QualityIssues (train and val; its test split
has no labels). VizWiz-Classification is our test set, and its 8,900 images are themselves
VizWiz train/val/test photos, listed by name in its annotations.json. So every source on that
list is removed, and so is any source whose perceptual hash (64-bit dHash, Hamming distance <=
`exclude_hamming`) matches a test image: the same scene shot twice, or a re-saved copy. That way
no test photo is ever redrawn into training data. Near-blank photos (almost all one shade) are
only checked by name, because their hashes are meaningless and would match each other.

Get the data with scripts/download_vizwiz.sh.

Each kept source is EXIF-rotated, center-cropped to a square, resized to the generation size and
saved under <output_dir>/sources/images/. sources.jsonl lists them with the annotator votes for
each flaw (0-5 of 5 annotators): BLR blur, BRT too bright, DRK too dark, FRM framing, OBS
obstruction, ROT rotation, OTH other, NON no flaws. Thresholding votes into labels is left to
the data loaders.

The manifest step reads sources.jsonl, so prepare sources before building an img2img manifest.
Re-running with an unchanged config does nothing.

    python -m camawaremoe.generation.sources --config configs/generate/schnell_i2i.yaml
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from ..utils.io import read_jsonl, write_jsonl
from ..utils.paths import resolve_data_path
from .common import is_img2img, load_generation_config, sources_dir

FLAW_CODES = {"BLR", "BRT", "DRK", "FRM", "NON", "OBS", "OTH", "ROT"}
FLAT_STD = 4.0  # thumbnail brightness std (0-255) below which a photo counts as near-blank


def parse_annotations(entries, split):
    """VizWiz-QualityIssues entries -> [{name, split, flaws, unrecognizable}].

    Expected entry: {"image": "VizWiz_train_00000000.jpg", "flaws": {"BLR": 1, ...}, "unrecognizable": 0}
    """
    if not isinstance(entries, list):
        raise ValueError(f"expected a JSON list of annotations, got {type(entries).__name__}")
    out = []
    for e in entries:
        if not isinstance(e, dict) or "image" not in e or not isinstance(e.get("flaws"), dict):
            raise ValueError(f"unexpected annotation format: {json.dumps(e)[:200]}")
        unknown = set(e["flaws"]) - FLAW_CODES
        if unknown:
            raise ValueError(f"unknown flaw codes {sorted(unknown)} in {e['image']}")
        out.append({"name": e["image"], "split": split, "flaws": {k: int(v) for k, v in sorted(e["flaws"].items())},
                    "unrecognizable": int(e.get("unrecognizable", 0))})
    return out


def open_upright(path):
    """Open an image the way a viewer shows it (EXIF orientation applied), as RGB."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _thumb(image):
    return np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)


def dhash_bits(image):
    """64-bit difference hash: is each pixel brighter than its right neighbour, on a 9x8 thumbnail."""
    a = _thumb(image)
    return (a[:, 1:] > a[:, :-1]).reshape(-1)


def is_flat(image):
    """Near-blank (e.g. a photo of a dark pocket): its dHash is just noise, useless for matching."""
    return float(_thumb(image).std()) < FLAT_STD


def bits_to_hex(bits):
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hex_to_bits(h):
    return np.array([c == "1" for c in f"{int(h, 16):064b}"])


def nearest(query, ref, chunk=4096):
    """For each row of query (N,64 bool), (index, Hamming distance) of the closest row of ref (M,64 bool)."""
    q, r = query.astype(np.float32), ref.astype(np.float32)
    idx, dist = np.empty(len(q), dtype=np.int64), np.empty(len(q), dtype=np.int64)
    for i in range(0, len(q), chunk):
        qc = q[i:i + chunk]
        d = qc @ (1 - r).T + (1 - qc) @ r.T  # number of differing bits
        idx[i:i + chunk] = d.argmin(axis=1)
        dist[i:i + chunk] = np.rint(d.min(axis=1))
    return idx, dist


def center_square(image, size):
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return image.crop((left, top, left + s, top + s)).resize((size, size), Image.Resampling.LANCZOS)


def _hash_one(path):
    """(dhash hex, size, near-blank?, error) for one image file."""
    try:
        im = open_upright(path)
        return bits_to_hex(dhash_bits(im)), im.size, is_flat(im), None
    except Exception as e:  # a corrupt file is reported, not fatal
        return None, None, None, f"{type(e).__name__}: {e}"


def _prepare_one(args):
    src, dest, size = args
    try:
        if dest.exists():
            with Image.open(dest) as im:
                if im.size == (size, size):
                    return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.jpg")
        center_square(open_upright(src), size).save(tmp, format="JPEG", quality=95)
        os.replace(tmp, dest)
        return None
    except Exception as e:
        return f"{src}: {type(e).__name__}: {e}"


def parallel_map(fn, items, desc, workers):
    with Pool(workers) as pool:
        return list(tqdm(pool.imap(fn, items, chunksize=64), total=len(items), desc=desc, unit="img",
                         disable=not sys.stderr.isatty()))


def test_image_names(data):
    """Image file names from VizWiz-Classification's annotations.json ({"images": [name, ...]})."""
    images = data.get("images") if isinstance(data, dict) else None
    if not isinstance(images, list) or not images:
        raise ValueError("expected {\"images\": [\"VizWiz_..jpg\", ...]} in the VizWiz-Classification annotations")
    return {i if isinstance(i, str) else i["file_name"] for i in images}


def split_of(name):
    """'VizWiz_val_00005256.jpg' -> 'val'."""
    return name.split("_")[1]


def load_sources(cfg):
    """The prepared source pool (sources.jsonl rows), or exit with instructions if it isn't there."""
    rows = read_jsonl(sources_dir(cfg) / "sources.jsonl")
    if not rows:
        sys.exit(f"No img2img sources at {sources_dir(cfg)}. Run: python -m camawaremoe.generation.sources "
                 "--config <this config>")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell.yaml)")
    p.add_argument("--force", action="store_true",
                   help="rebuild even though sources.jsonl exists from different settings")
    p.add_argument("--no-exclusion", action="store_true",
                   help="skip removing VizWiz-Classification images (local testing only: the result must "
                        "not be used for training)")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    if not is_img2img(cfg):
        print("Not an img2img config (mode is not img2img): no sources to prepare.")
        return
    scfg = cfg["sources"]
    out = sources_dir(cfg)
    settings = {"sources": scfg, "size": cfg["width"], "exclusion": not args.no_exclusion}
    settings_path = out / "sources_config.json"
    if (out / "sources.jsonl").exists() and settings_path.exists():
        if json.loads(settings_path.read_text()) == settings:
            print(f"Sources already prepared in {out} ({len(read_jsonl(out / 'sources.jsonl'))} images).")
            return
        if not args.force:
            sys.exit(f"{out} was prepared with different settings. Manifests built from it would no longer "
                     "match. Re-run with --force only if no run uses the old sources.")
    if cfg["width"] != cfg["height"]:
        sys.exit("img2img sources are square crops: set width == height in the config.")

    # 1. Annotations, and the image file for each.
    annotated = []
    for split, rel in scfg["annotations"].items():
        path = resolve_data_path(rel)
        if not path.exists():
            sys.exit(f"Missing VizWiz-QualityIssues annotations for {split}: {path}")
        annotated += parse_annotations(json.loads(path.read_text()), split)
    image_dirs = {split: resolve_data_path(rel) for split, rel in scfg["image_dirs"].items()}
    found, missing = [], 0
    for a in annotated:
        path = image_dirs[a["split"]] / a["name"]
        if path.exists():
            found.append((a, path))
        else:
            missing += 1
    print(f"{len(annotated)} annotated images, {len(found)} found on disk ({missing} missing).")
    if not found:
        sys.exit(f"No annotated images found under {sorted(str(d) for d in image_dirs.values())}.")

    # 2. Perceptual hashes of the sources and of the test set.
    hashes = parallel_map(_hash_one, [path for _, path in found], "Hashing sources", args.workers)
    excluded, candidates = [], []
    for (a, path), (h, size, flat, err) in zip(found, hashes, strict=True):
        if err:
            excluded.append({"name": a["name"], "split": a["split"], "reason": f"unreadable: {err}"})
        else:
            candidates.append((a, path, h, size, flat))

    if args.no_exclusion:
        print("WARNING: VizWiz-Classification overlap check skipped (--no-exclusion). "
              "Do not train on images generated from these sources.")
    else:
        list_path = resolve_data_path(scfg["exclude_list"])
        if not list_path.exists():
            sys.exit(f"VizWiz-Classification annotations not found: {list_path}. They're needed to remove test "
                     "images from the sources: run scripts/download_vizwiz.sh (or pass --no-exclusion for a "
                     "local test).")
        names = test_image_names(json.loads(list_path.read_text()))
        ref_paths = [image_dirs[split_of(n)] / n for n in sorted(names) if split_of(n) in image_dirs]
        ref_paths = [p for p in ref_paths if p.exists()]
        if len(ref_paths) < len(names):
            print(f"WARNING: only {len(ref_paths)} of the {len(names)} VizWiz-Classification images are on disk, "
                  "so only those are checked for look-alike sources (all are still removed by name).")
        if not ref_paths:
            sys.exit("None of the VizWiz-Classification images are on disk (sources.image_dirs), so look-alike "
                     "sources can't be found. Run scripts/download_vizwiz.sh first.")
        ref = parallel_map(_hash_one, ref_paths, "Hashing VizWiz-Classification", args.workers)
        ref_ok = [(p, h) for p, (h, _, flat, err) in zip(ref_paths, ref, strict=True) if not err and not flat]
        if candidates and ref_ok:
            idx, dist = nearest(np.stack([hex_to_bits(h) for _, _, h, _, _ in candidates]),
                                np.stack([hex_to_bits(h) for _, h in ref_ok]))
        else:
            idx = dist = np.full(len(candidates), 64)
        kept, by_name, by_hash = [], 0, 0
        for (a, path, h, size, flat), i, d in zip(candidates, idx, dist, strict=True):
            if a["name"] in names:
                by_name += 1
                excluded.append({"name": a["name"], "split": a["split"], "reason": "VizWiz-Classification test image"})
            elif not flat and d <= scfg["exclude_hamming"]:
                by_hash += 1
                excluded.append({"name": a["name"], "split": a["split"], "reason": "looks like a test image",
                                 "test_image": ref_ok[i][0].name, "hamming": int(d)})
            else:
                kept.append((a, path, h, size, flat))
        print(f"Removed {by_name} sources that are VizWiz-Classification test images, and {by_hash} more that "
              f"look like one (checked against {len(ref_ok)} test images; near-blank ones skipped).")
        candidates = kept

    # 3. Square crops at generation size.
    size = cfg["width"]
    rows = [{"id": Path(a["name"]).stem, "file": f"images/{Path(a['name']).stem}.jpg", "split": a["split"],
             "flaws": a["flaws"], "unrecognizable": a["unrecognizable"], "dhash": h,
             "original_size": list(sz)} for a, _, h, sz, _ in candidates]
    errors = [e for e in parallel_map(_prepare_one, [(path, out / r["file"], size) for (_, path, *_), r
                                                    in zip(candidates, rows, strict=True)],
                                      "Cropping sources", args.workers) if e]
    if errors:
        sys.exit(f"{len(errors)} sources failed to crop, e.g. {errors[0]}")

    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r["id"])
    write_jsonl(out / "sources.jsonl", rows)
    write_jsonl(out / "excluded.jsonl", excluded)
    settings_path.write_text(json.dumps(settings, indent=1))

    votes = {code: sum(r["flaws"].get(code, 0) >= 3 for r in rows) for code in sorted(FLAW_CODES)}
    print(f"\nWrote {len(rows)} sources to {out / 'sources.jsonl'} ({len(excluded)} excluded, see excluded.jsonl).")
    print("Sources with each flaw (majority, >= 3 of 5 annotators): "
          + ", ".join(f"{k} {v}" for k, v in votes.items()))


if __name__ == "__main__":
    main()
