"""Create a tiny fake ImageNet-ES + Tiny-ImageNet with the real folder layout, for smoke tests.

    python tests/make_dummy_data.py
    bash tests/smoke_test.sh

Captures are the reference image scaled by the setting's exposure plus ISO-dependent noise,
so the GAN evaluation has real structure to find.
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

import meta as M

ROOT = Path("tests/dummy")
rng = np.random.default_rng(0)
WNIDS = [f"n{i:08d}" for i in range(200)]
USED = WNIDS[:3]


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def capture(ref, iso, t, n, light):
    gain = (iso * t / n ** 2) / 2.0 * (1.0 if light == "l1" else 0.15)  # l1 = lights on
    noisy = ref * min(gain, 3.0) + rng.normal(0, 2 + 6 * math.log2(iso / 100), ref.shape)
    return np.kron(noisy, np.ones((2, 2, 1)))  # captures are larger than the 64x64 references


def main():
    shutil.rmtree(ROOT, ignore_errors=True)  # start fresh so reruns don't pile up files
    es = ROOT / "ImageNet-ES"
    n_scene = 0
    for split, n_param in [("es-val", 64), ("es-test", 27)]:
        ref_dir = es / split / ("sampled_tin_no_resize" if split == "es-val" else "sampled_tin_no_resize2")
        for w in USED:
            for s in range(5):
                n_scene += 1
                fname = f"ILSVRC2012_val_{n_scene:08d}.JPEG"
                ref = rng.uniform(0, 255, (64, 64, 3))
                save(ref, ref_dir / w / fname)
                for light in ["l1", "l5"]:
                    for k in range(1, n_param + 1):
                        iso, t, n = M.settings_for_param(split, k)
                        save(capture(ref, iso, t, n, light), es / split / "param_control" / light / f"param_{k}" / w / fname)
                    for k in range(1, 6):
                        save(capture(ref, 800, 1 / 60, 8.0, light), es / split / "auto_exposure" / light / f"param_{k}" / w / fname)
    tiny = ROOT / "tiny-imagenet-200"
    tiny.mkdir(parents=True, exist_ok=True)
    (tiny / "wnids.txt").write_text("\n".join(WNIDS) + "\n")
    for w in USED:
        for i in range(20):
            save(rng.uniform(0, 255, (64, 64, 3)), tiny / "train" / w / "images" / f"{w}_{i}.JPEG")
    # VizWiz: dark/blurry-ish photos of varied sizes; the first 10 are "test" photos to exclude.
    vz = ROOT / "VizWiz"
    names = []
    for i in range(60):
        split = "train" if i < 45 else "val"
        name = f"VizWiz_{split}_{i:08d}.jpg"
        h, w = int(rng.integers(80, 140)), int(rng.integers(80, 140))
        img = rng.uniform(0, 120, (h, w, 3)) + rng.normal(0, 20, (h, w, 3))
        save(img, vz / split / name)
        names.append(name)
    (ROOT / "classification_gt.json").write_text(json.dumps({n: {"labels": []} for n in names[:10]}))
    print(f"dummy data in {ROOT}")


if __name__ == "__main__":
    main()
