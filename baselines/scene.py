"""Objects in real-looking scenes: a Tiny ImageNet object pasted onto a real VizWiz background before the flaws.

    python -m baselines.scene --make            # once: backgrounds.csv and the background bank
    python -m baselines.scene --check           # is the object still recognisable? (ResNet-50 top-5)
    python -m baselines.scene --picture         # a few composites

Backgrounds: ONLY VizWiz photos of the fit split (baselines.flaw_split) labelled with no flaw ("none"): never a val
or test photo, nor a near-duplicate of a test photo, so flaw_check on val (and the one final test run) stays fair.
--make writes <data root>/baselines/index/backgrounds.csv (name, path) and backgrounds_160.npy (each photo
centre-cropped to a square and shrunk to 160 px), which in_scene reads.

in_scene (augment.flawed_photo calls it with chance FlawModel.p_scene):
    the object   a soft mask from the Tiny photo itself, no model: pixels whose colour differs from the photo's
                 border, times a centre prior, smoothed, with the centre always kept (Tiny objects are centred).
                 No segmentation model is used: none installs on a laptop without a sizeable download, and the
                 ones that do (VOC classes) don't know most Tiny ImageNet classes.
    the scene    a random crop (FlawModel.scene_crop of the side) of a random background, at the photo's size
    pasting      the object at FlawModel.scene_scale of the width, its centre up to scene_shift from the middle,
                 its colour moved scene_match of the way toward the background's mean, with soft edges
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .common import index_dir, runs_dir

BACKGROUNDS_CSV = "backgrounds.csv"
BANK = "backgrounds_160.npy"
BANK_SIZE = 160
_BANK = None


def background_rows(index=None):
    """The fit split's photos labelled with no flaw; asserts none is a val / test photo or a near-duplicate."""
    from .data import read_index
    from .flaw_split import read_split, split_rows
    rows = [r for r in split_rows("fit", index) if r["flags"] == "none"]
    split = read_split(index)
    banned = set(read_index("vizwiz_test", index).name) | set(split[split.split != "fit"].name)
    leaked = {r["name"] for r in rows} & banned
    assert not leaked, f"{len(leaked)} val / test / near-duplicate photos among the backgrounds"
    return rows


def make_bank(index=None, workers=8):
    import pandas as pd

    from .flaw_check import load_many
    rows = background_rows(index)
    arr = load_many([r["path"] for r in rows], BANK_SIZE, workers)
    out = index_dir(index)
    pd.DataFrame({"name": [r["name"] for r in rows], "path": [str(r["path"]) for r in rows]}).to_csv(
        out / BACKGROUNDS_CSV, index=False)
    np.save(out / BANK, arr)
    print(f"{len(rows)} backgrounds (fit split, no flaw) -> {out / BACKGROUNDS_CSV}, {out / BANK} {arr.shape}")


def bank(index=None):
    """The background bank (N, 160, 160, 3) uint8, memory-mapped; loaded once per process."""
    global _BANK
    if _BANK is None:
        path = index_dir(index) / BANK
        if not path.exists():
            raise SystemExit(f"{path} not found: run python -m baselines.scene --make (the flaw model has p_scene > 0)")
        names = set(_read_csv(index_dir(index) / BACKGROUNDS_CSV))
        _check_names(names, index)
        _BANK = np.load(path, mmap_mode="r")
    return _BANK


def _read_csv(path):
    import pandas as pd
    return pd.read_csv(path).name.tolist()


def _check_names(names, index):
    """The bank's photos must all be fit-split photos (re-checked against the split on every load)."""
    from .flaw_split import read_split
    split = read_split(index)
    fit = set(split[split.split == "fit"].name)
    assert names <= fit, f"{len(names - fit)} background photos are not in the fit split"


def object_mask(arr):
    """A soft mask (H, W) in 0-1 of the object in a Tiny photo (float H x W x 3, 0-1): colour distance to the
    border pixels times a centre prior, smoothed; the centre is always kept."""
    h, w = arr.shape[:2]
    b = max(2, w // 16)
    border = np.concatenate([arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3),
                             arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)])
    border = border[np.linspace(0, len(border) - 1, min(len(border), 96)).astype(int)]
    d = np.sqrt(((arr[:, :, None, :] - border[None, None]) ** 2).sum(-1)).min(-1)
    d = np.clip(d / (np.percentile(d, 95) + 1e-6), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx + 0.5) / w - 0.5) ** 2 + ((yy + 0.5) / h - 0.5) ** 2
    prior = np.exp(-r2 / (2 * 0.3 ** 2))
    m = d ** 0.7 * prior
    m = m / (m.max() + 1e-6)
    m = _blur(m, w * 0.04)
    m = np.clip((m - 0.15) / 0.45, 0, 1)
    m = np.maximum(m, np.exp(-r2 / (2 * 0.14 ** 2)))          # the middle of the photo is the object
    return _blur(m, w * 0.03)


def _blur(m, radius):
    img = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(float(radius))), np.float32) / 255


def in_scene(img, rng, fm, bg=None):
    """The Tiny photo's object pasted onto a random crop of a real background (see the module docstring)."""
    w, h = img.size
    bg = bank() if bg is None else bg
    src = bg[rng.integers(len(bg))]
    c = int(round(rng.uniform(*fm.scene_crop) * BANK_SIZE))
    x0, y0 = rng.integers(0, BANK_SIZE - c + 1), rng.integers(0, BANK_SIZE - c + 1)
    back = np.asarray(Image.fromarray(np.asarray(src[y0:y0 + c, x0:x0 + c])).resize((w, h), Image.BICUBIC),
                      np.float32) / 255
    obj = np.asarray(img.convert("RGB"), np.float32) / 255
    mask = object_mask(obj)
    s = rng.uniform(*fm.scene_scale)
    ow, oh = max(4, int(round(s * w))), max(4, int(round(s * h)))
    obj = np.asarray(Image.fromarray((obj * 255).astype(np.uint8)).resize((ow, oh), Image.LANCZOS), np.float32) / 255
    mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((ow, oh), Image.BILINEAR),
                      np.float32)[..., None] / 255
    # the object takes on some of the room's light and colour
    om = (obj * mask).sum((0, 1)) / (mask.sum() + 1e-6)
    ratio = np.clip(back.reshape(-1, 3).mean(0) / (om + 1e-3), 0.5, 2.0)
    obj = np.clip(obj * (1 + fm.scene_match * (ratio - 1)), 0, 1)
    cx = w / 2 + rng.uniform(-1, 1) * fm.scene_shift * w
    cy = h / 2 + rng.uniform(-1, 1) * fm.scene_shift * h
    px = int(np.clip(round(cx - ow / 2), 0, w - ow))
    py = int(np.clip(round(cy - oh / 2), 0, h - oh))
    out = back.copy()
    region = out[py:py + oh, px:px + ow]
    out[py:py + oh, px:px + ow] = region * (1 - mask) + obj * mask
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))


# --------------------------------------------------------------------------
# Is the object still recognisable?
# --------------------------------------------------------------------------
def recognisable(fm, n=1000, seed=0, device=None, index=None):
    """ImageNet-pretrained ResNet-50 top-1 / top-5 (1000-way, the Tiny class's ImageNet-1k index) on n Tiny tune
    photos: plain, and pasted into a scene with fm's scene settings (no flaws)."""
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    from camawaremoe.utils.device import pick_device

    from .classes import TINY_IN_1K
    from .data import tiny_from_index
    device = pick_device(device)
    _, tune = tiny_from_index(index)
    pick = np.random.default_rng(seed).choice(len(tune), min(n, len(tune)), replace=False)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
    tf = ResNet50_Weights.IMAGENET1K_V2.transforms()
    plain, scene, labels = [], [], []
    for k, i in enumerate(pick):
        img = Image.open(tune[i][0]).convert("RGB")
        plain.append(img)
        scene.append(in_scene(img, np.random.default_rng([seed, 7, k]), fm))
        labels.append(TINY_IN_1K[tune[i][1]])
    labels = torch.tensor(labels)

    def acc(imgs):
        hit1 = hit5 = 0
        with torch.no_grad():
            for j in range(0, len(imgs), 64):
                x = torch.stack([tf(im) for im in imgs[j:j + 64]]).to(device)
                top = model(x).topk(5, -1).indices.cpu()
                y = labels[j:j + 64, None]
                hit1 += int((top[:, :1] == y).any(-1).sum())
                hit5 += int((top == y).any(-1).sum())
        return hit1 / len(imgs), hit5 / len(imgs)
    (p1, p5), (s1, s5) = acc(plain), acc(scene)
    return {"n": len(pick), "plain_top1": p1, "plain_top5": p5, "scene_top1": s1, "scene_top5": s5,
            "drop_top5_points": 100 * (p5 - s5), "scene": {k: getattr(fm, k) for k in
                                                          ("scene_scale", "scene_shift", "scene_match", "scene_crop")}}


def picture(fm, path, k=8, seed=0, size=64, zoom=2):
    from .data import tiny_from_index
    train, _ = tiny_from_index()
    pick = np.random.default_rng(seed).choice(len(train), k, replace=False)
    t = size * zoom
    canvas = Image.new("RGB", (k * (t + 3), 3 * (t + 3)), "white")
    for j, i in enumerate(pick):
        img = Image.open(train[i][0]).convert("RGB").resize((size, size))
        m = object_mask(np.asarray(img, np.float32) / 255)
        rows = [img, Image.fromarray((m * 255).astype(np.uint8)).convert("RGB"),
                in_scene(img, np.random.default_rng([seed, j]), fm)]
        for r, im in enumerate(rows):
            canvas.paste(im.resize((t, t), Image.NEAREST), (j * (t + 3), r * (t + 3)))
    canvas.save(path)


def main(argv=None):
    from .augment import load_flaw_model
    from .common import FLAW_JSON
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make", action="store_true", help="write backgrounds.csv and the background bank")
    p.add_argument("--check", action="store_true", help="ResNet-50 top-5 on plain vs pasted Tiny photos")
    p.add_argument("--picture", action="store_true")
    p.add_argument("--flaw-model", default=str(FLAW_JSON), help="its scene settings are used")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--index")
    p.add_argument("--out", help="folder (default <data root>/runs/baselines/scene_check)")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else runs_dir() / "scene_check"
    if args.make:
        make_bank(args.index)
    fm = load_flaw_model(args.flaw_model)
    if args.check:
        out.mkdir(parents=True, exist_ok=True)
        r = recognisable(fm, args.n, args.seed, args.device, args.index)
        (out / "scene_check.json").write_text(json.dumps(r, indent=2) + "\n")
        print(f"ResNet-50 on {r['n']} Tiny tune photos: top-5 plain {100 * r['plain_top5']:.1f}%, in a scene "
              f"{100 * r['scene_top5']:.1f}% (drop {r['drop_top5_points']:.1f} points); top-1 "
              f"{100 * r['plain_top1']:.1f}% -> {100 * r['scene_top1']:.1f}%")
    if args.picture:
        out.mkdir(parents=True, exist_ok=True)
        picture(fm, out / "scene_examples.png")
        print(f"Wrote {out / 'scene_examples.png'}")


if __name__ == "__main__":
    main()
