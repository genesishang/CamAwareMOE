"""VizWiz photos for generator 2, with the VizWiz-Classification test photos removed.

    python -m gan.vizwiz_data --exclude path/to/classification_gt.json,path/to/annotations.json

Finds every image under VIZWIZ_ROOT, drops any photo named in the exclude file(s), and writes
vizwiz_pool.csv (path, role). 95% train / 5% tune; tune photos are only used to measure
realism. Excluding by filename keeps the 8,900 test photos (and anything else listed) out
of generator 2 entirely, so the VizWiz accuracy test stays clean.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

import config as C

_IMG = (".jpg", ".jpeg", ".png")


def _names_from(obj):
    names = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower().endswith(_IMG):
                names.add(Path(k).name)
            if isinstance(v, (list, dict)) and k in ("images", "annotations", "data"):
                names |= _names_from(v)
        for key in ("file_name", "image", "filename", "image_name"):
            if isinstance(obj.get(key), str):
                names.add(Path(obj[key]).name)
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, str) and it.lower().endswith(_IMG):
                names.add(Path(it).name)
            elif isinstance(it, dict):
                names |= _names_from(it)
    return names


def load_exclude(paths):
    names = set()
    for p in paths:
        got = _names_from(json.load(open(p)))
        print(f"{p}: {len(got)} filenames to exclude")
        names |= got
    return names


def build(root, exclude_paths, out, tune_frac=0.05, seed=C.SEED):
    if not exclude_paths:
        raise SystemExit("Refusing to build without --exclude: the VizWiz-Classification test "
                         "photos must be removed. Pass classification_gt.json and/or annotations.json.")
    excl = load_exclude(exclude_paths)
    if len(excl) < 8000:
        print(f"WARNING: only {len(excl)} excluded filenames; expected about 8,900. Check the JSON files.")
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in _IMG)
    kept = [p for p in files if p.name not in excl]
    rng = random.Random(seed)
    rows = [dict(path=str(p), role="tune" if rng.random() < tune_frac else "train") for p in kept]
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(files)} VizWiz images found, {len(files) - len(kept)} excluded, {len(kept)} kept "
          f"({(df.role == 'train').sum()} train / {(df.role == 'tune').sum()} tune) -> {out}")
    return df


class ImageSet(Dataset):
    """Images from a CSV's path column, as [-1, 1] tensors of size res x res.

    random_crop: resize the short side to 1.12x res, then random crop + flip (training).
    Otherwise: resize short side to res and center crop.
    """

    def __init__(self, csv, role, res, random_crop=True, stretch=False):
        df = pd.read_csv(csv)
        self.paths = df[df.role == role].path.tolist()
        if stretch:  # 64x64 Tiny-ImageNet images: square already, just resize
            self.tf = T.Compose([T.Resize((res, res), antialias=True), T.RandomHorizontalFlip()]
                                if random_crop else [T.Resize((res, res), antialias=True)])
        elif random_crop:
            self.tf = T.Compose([T.Resize(int(res * 1.12), antialias=True), T.RandomCrop(res),
                                 T.RandomHorizontalFlip()])
        else:
            self.tf = T.Compose([T.Resize(res, antialias=True), T.CenterCrop(res)])
        self.to = T.ToTensor()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.to(self.tf(Image.open(self.paths[i]).convert("RGB"))) * 2 - 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.VIZWIZ_ROOT))
    ap.add_argument("--exclude", default=",".join(C.VIZWIZ_EXCLUDE),
                    help="comma-separated JSON files listing VizWiz-Classification photos")
    ap.add_argument("--out", default=str(C.VIZWIZ_POOL_INDEX))
    a = ap.parse_args()
    build(a.root, [p for p in a.exclude.split(",") if p], a.out)
