"""Save the systematically augmented Tiny-ImageNet images as training sets in the index format.

    python -m baselines.export                     # flaws, camera, mixed; 1 version each
    python -m baselines.export --versions 2 --modes camera
    python -m baselines.export --classes 3         # quick test on 3 classes

For every Tiny-ImageNet image with role train (and, in index_tune.csv, role
tune: the 50 per class held out) it saves --versions damaged copies per mode
under <data root>/synthetic/systematic_<mode>/<wnid>/<stem>_v<k>.jpg (JPEG
quality 95), using the same damage as training (TinyAugmented, the calibrated
camera model when configs/baselines/camera_model.json exists, uniform flaw
weights). baselines.train and baselines.classifier take the index_train.csv
with --extra. Each copy is repeatable: its random generator is
seeded from (--seed, version, image number).

index_train.csv / index_tune.csv have the columns
    path, wnid, label, role, source, capture, light, iso, shutter, aperture, has_settings
plus `flaw`:
    source        "systematic"
    capture       "manual" for camera-simulated images (settings filled in,
                  has_settings True), "vizwiz_style" for the six flaws,
                  "clean" for images left undamaged
    flaw          dark / bright / blur / framing / rotation / obscured / camera / clean
Resumable: images already on disk are kept (their rows are rebuilt the same way).
"""
import argparse
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from camawaremoe.utils.paths import resolve_data_path

from .common import stored_path
from .data import TinyAugmented, read_index

COLUMNS = ["path", "wnid", "label", "role", "source", "capture", "light",
           "iso", "shutter", "aperture", "has_settings", "flaw"]


def _work(job):
    """Augment one chunk of images for one mode/version; returns index rows."""
    mode, version, seed, offset, items, rows, out_root = job
    ds = TinyAugmented(items, mode, transform=None, p_clean=0.2, flaw_weights="uniform",
                       fixed=True, seed=seed * 1000 + version)
    # Seed each image by its position in the whole set, not in this chunk.
    ds._rng = lambda i: np.random.default_rng([ds.seed, offset + i])
    out = []
    for local, ((path, label), r) in enumerate(zip(items, rows, strict=True)):
        dest = Path(out_root) / r["wnid"] / f"{Path(path).stem}_v{version}.jpg"
        img, _, info = ds[local]
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            img.save(tmp, "JPEG", quality=95)
            os.replace(tmp, dest)
        cam = info["flaw"] == "camera"
        out.append(dict(path=stored_path(dest), wnid=r["wnid"], label=label, role=r["role"], source="systematic",
                        capture="manual" if cam else ("clean" if info["flaw"] == "clean" else "vizwiz_style"),
                        light=info.get("light") if cam else None,
                        iso=info["iso"] if cam else None, shutter=info["shutter"] if cam else None,
                        aperture=info["aperture"] if cam else None, has_settings=cam, flaw=info["flaw"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", default=["flaws", "camera", "mixed"])
    p.add_argument("--versions", type=int, default=1, help="augmented copies per image and mode")
    p.add_argument("--roles", nargs="+", default=["train", "tune"])
    p.add_argument("--out", default="synthetic", help="parent folder (relative to the data root)")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--classes", type=int, default=None, help="quick test: only the first N classes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = p.parse_args(argv)

    tiny = read_index("tiny_imagenet", args.index)
    if args.classes:
        tiny = tiny[tiny.label < args.classes]
    for mode in args.modes:
        out_root = resolve_data_path(args.out) / f"systematic_{mode}"
        for role in args.roles:
            df = tiny[tiny.role == role].reset_index(drop=True)
            items = [(Path(pth), int(lab)) for pth, lab in zip(df.path, df.label, strict=True)]
            meta = [{"wnid": w, "role": role} for w in df.wnid]
            jobs = []
            n_chunks = max(1, args.workers * 4)
            size = math.ceil(len(items) / n_chunks)
            for v in range(args.versions):
                for c in range(0, len(items), size):
                    jobs.append((mode, v, args.seed, c, items[c:c + size], meta[c:c + size], str(out_root)))
            rows = []
            with Pool(args.workers) as pool:
                for part in pool.imap(_work, jobs):
                    rows += part
            index = pd.DataFrame(rows, columns=COLUMNS)
            index.to_csv(out_root / f"index_{role}.csv", index=False)
            print(f"systematic_{mode} {role}: {len(index)} images "
                  f"({dict(index.capture.value_counts())}) -> {out_root / f'index_{role}.csv'}", flush=True)


if __name__ == "__main__":
    main()
