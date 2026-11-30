"""Download only the VizWiz-Classification photos we test on, plus their labels.

    uv sync --extra downloads
    uv run python scripts/download_vizwiz_cls.py            # photos with a class shared with Tiny-ImageNet
    uv run python scripts/download_vizwiz_cls.py --all      # all 8,900 classification photos
    uv run python scripts/download_vizwiz_cls.py --check

VizWiz-Classification is 8,900 ordinary VizWiz photos (from VizWiz's own
train / val / test splits) with ImageNet-1K labels and quality flags. Only
2,397 of them show at least one of the 55 classes shared with Tiny-ImageNet,
so we fetch just those photos (full size, ~1.1 GB) out of the big VizWiz zips
(18.8 GB) without downloading the zips. That's enough for the baselines' VizWiz test; main's
VizWiz-Classification test (all 200 classes) and the img2img sources need scripts/download_vizwiz.sh.

Writes, in the same layout as scripts/download_vizwiz.sh, under the data root:
    vizwiz/classification/annotations.json     the 8,900 photo names and 200 categories
    vizwiz/classification/ground_truth.json    labels (ImageNet-1K ids) and quality flags
    vizwiz/images/{train,val,test}/VizWiz_*.jpg
Resumable: photos already on disk are skipped.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

from baselines.classes import TINY_IN_1K
from camawaremoe.utils.paths import resolve_data_path

BASE = "https://vizwiz.cs.colorado.edu"
ANNOTATIONS = "https://storage.googleapis.com/vw-c/annotations.json"
GROUND_TRUTH = f"{BASE}/VizWiz_all_answers/classification_gt.json"
ZIP = BASE + "/VizWiz_final/images/{split}.zip"


def fetch(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)


def wanted_photos(gt, everything=False):
    """Photo names whose labels include a Tiny-ImageNet class (or all of them)."""
    tiny = set(TINY_IN_1K)
    return sorted(k for k, v in gt.items() if everything or any(lab in tiny for lab in v["labels"]))


def download_split(split, names, out, workers):
    from remotezip import RemoteZip
    todo = [n for n in names if not (out / split / n).exists()]
    if not todo:
        return 0
    with RemoteZip(ZIP.format(split=split)) as z:
        where = {i.filename.split("/")[-1]: i.filename for i in z.infolist()}
    missing = [n for n in todo if n not in where]
    if missing:
        print(f"{split}: {len(missing)} photos not in the zip, e.g. {missing[:3]}")
    todo = [n for n in todo if n in where]
    parts = [todo[i::workers] for i in range(workers)]
    (out / split).mkdir(parents=True, exist_ok=True)
    bar = tqdm(total=len(todo), desc=split, unit="photo", mininterval=5)

    def job(part):
        with RemoteZip(ZIP.format(split=split)) as z:
            for n in part:
                dest = out / split / n
                tmp = dest.with_name(n + ".part")
                tmp.write_bytes(z.read(where[n]))
                os.replace(tmp, dest)
                bar.update(1)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, parts))
    bar.close()
    return len(missing)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="vizwiz", help="relative to the data root")
    p.add_argument("--all", action="store_true", help="all 8,900 photos, not only the Tiny-shared ones")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = resolve_data_path(args.out)
    cls = out / "classification"

    fetch(ANNOTATIONS, cls / "annotations.json")
    fetch(GROUND_TRUTH, cls / "ground_truth.json")
    gt = json.load(open(cls / "ground_truth.json"))
    names = wanted_photos(gt, args.all)
    by_split = {}
    for n in names:
        by_split.setdefault(n.split("_")[1], []).append(n)

    if not args.check:
        for split, ns in sorted(by_split.items()):
            download_split(split, ns, out / "images", args.workers)

    total = 0
    for split, ns in sorted(by_split.items()):
        have = sum((out / "images" / split / n).exists() for n in ns)
        total += have
        print(f"{split:5s} {have} / {len(ns)} photos")
    print(f"{total} / {len(names)} photos on disk in {out / 'images'}")


if __name__ == "__main__":
    main()
