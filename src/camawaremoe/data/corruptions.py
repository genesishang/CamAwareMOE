"""Picture-taking mistakes the camera simulator can't make, each labelled with its VizWiz flag.
Configured by configs/corrupt/*.yaml.

    corrupt = Corruptions(load_piece("corrupt", "vizwiz_v1"))
    image, flaws = corrupt(photo)          # PIL in, PIL out; flaws e.g. ["FRM", "OBS"]

    framing    FRM  an off-centre crop pushed against one side, cutting part of the object off
    occlusion  OBS  a finger-like, out-of-focus skin-tone shape reaching in from an edge
    rotation   ROT  the photo turned 90, 180 or 270 degrees (phone held sideways or upside down)

Each is applied independently with its own probability, in that order, on the full photo before
it is cropped to the model's input. Too dark, too bright and motion blur are left to camera_sim.py,
which renders them together with the exposure that causes them.

Preview a photo with each corruption forced on:

    python -m camawaremoe.data.corruptions --preview photo.jpg
"""

import argparse
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .camera_sim import fresh_rng

ROTATIONS = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}
SKIN_TONES = [(255, 219, 172), (241, 194, 125), (224, 172, 105), (198, 134, 66), (141, 85, 36), (92, 56, 30)]


class Corruptions:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, image, rng=None):
        """(corrupted image, list of VizWiz flags applied). Without an rng each call draws afresh."""
        rng = rng or fresh_rng()
        flaws = []
        for flag, key, apply in (("FRM", "framing", self.frame), ("OBS", "occlusion", self.occlude),
                                 ("ROT", "rotation", self.rotate)):
            if rng.random() < self.cfg[key]["p"]:
                image = apply(image, rng)
                flaws.append(flag)
        return image, flaws

    def frame(self, image, rng):
        """Keep a share of the area (same aspect), pushed as far as it goes in a random direction."""
        w, h = image.size
        side = math.sqrt(rng.uniform(*self.cfg["framing"]["keep"]))
        cw, ch = round(w * side), round(h * side)
        angle = rng.uniform(0, 2 * math.pi)
        left = round((w - cw) / 2 * (1 + math.cos(angle)))
        top = round((h - ch) / 2 * (1 + math.sin(angle)))
        return image.crop((left, top, left + cw, top + ch))

    def occlude(self, image, rng):
        """A rounded finger shape from a random edge point towards the middle, blurred as if too
        close to focus on, with a little shading so it isn't a flat colour."""
        c = self.cfg["occlusion"]
        image = image.convert("RGB")
        w, h = image.size
        short = min(w, h)
        width = rng.uniform(*c["width"]) * short
        reach = rng.uniform(*c["reach"]) * short
        start = edge_point(rng, w, h)
        # Aim roughly at the centre, so the finger points into the photo.
        aim = math.atan2(h / 2 - start[1], w / 2 - start[0]) + rng.normal(0, 0.35)
        end = (start[0] + reach * math.cos(aim), start[1] + reach * math.sin(aim))
        back = (start[0] - width * math.cos(aim), start[1] - width * math.sin(aim))  # extends past the edge

        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.line([back, end], fill=255, width=round(width))
        r = width / 2
        draw.ellipse([end[0] - r, end[1] - r, end[0] + r, end[1] + r], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(max(1.0, c["blur"] * width)))

        tone = np.array(SKIN_TONES[rng.integers(len(SKIN_TONES))], np.float32)
        tone = tone * rng.uniform(0.6, 1.1)   # lit from behind it is darker; under a lamp brighter
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        along = ((xx - start[0]) * math.cos(aim) + (yy - start[1]) * math.sin(aim)) / max(reach, 1)
        shade = 1.0 - 0.25 * np.clip(along, 0, 1)   # darker towards the tip, away from the light
        finger = np.clip(tone[None, None] * shade[..., None], 0, 255)
        alpha = np.asarray(mask, np.float32)[..., None] / 255
        out = np.asarray(image, np.float32) * (1 - alpha) + finger * alpha
        return Image.fromarray((out + 0.5).astype(np.uint8))

    def rotate(self, image, rng):
        angles = self.cfg["rotation"]["angles"]
        return image.transpose(ROTATIONS[int(angles[rng.integers(len(angles))])])


def edge_point(rng, w, h):
    """A random point on the image border."""
    t = rng.uniform(0, 2 * (w + h))
    if t < w:
        return (t, 0.0)
    if t < w + h:
        return (float(w), t - w)
    if t < 2 * w + h:
        return (t - w - h, float(h))
    return (0.0, t - 2 * w - h)


# --- preview ----------------------------------------------------------------------------------

def preview(corrupt, image, per_kind, size, seed):
    """A sheet: one row per corruption (forced on), the original first, then `per_kind` draws."""
    from torchvision import transforms as T

    fit = T.Compose([T.Resize(size), T.CenterCrop(size)])
    rng = np.random.default_rng(seed)
    kinds = [("framing", corrupt.frame), ("occlusion", corrupt.occlude), ("rotation", corrupt.rotate)]
    sheet = Image.new("RGB", (size * (per_kind + 1), size * len(kinds)), "white")
    for row, (_, apply) in enumerate(kinds):
        sheet.paste(fit(image.convert("RGB")), (0, row * size))
        for col in range(per_kind):
            sheet.paste(fit(apply(image.convert("RGB"), rng)), ((col + 1) * size, row * size))
    return sheet


def main():
    from pathlib import Path

    from ..utils.config import load_piece

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", required=True, help="a photo to corrupt")
    p.add_argument("--corrupt", default="vizwiz_v1", help="configs/corrupt/<name>.yaml (default: vizwiz_v1)")
    p.add_argument("--per-kind", type=int, default=4)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output path (default: <photo>_corruptions.jpg next to it)")
    args = p.parse_args()

    src = Path(args.preview)
    corrupt = Corruptions(load_piece("corrupt", args.corrupt))
    sheet = preview(corrupt, Image.open(src), args.per_kind, args.size, args.seed)
    dest = Path(args.out) if args.out else src.with_name(f"{src.stem}_corruptions.jpg")
    sheet.save(dest, quality=92)
    print(f"Wrote {dest} (rows: framing, occlusion, rotation)")


if __name__ == "__main__":
    main()
