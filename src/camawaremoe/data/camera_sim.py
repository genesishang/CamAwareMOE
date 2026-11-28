"""Camera simulator: turn a clean photo into the shot a phone would take in a given light, and
record the settings it used. Configured by configs/sim/*.yaml.

    sim = CameraSim(load_piece("sim", "phone_v1"))
    image, camera = sim(clean_image)      # PIL in, PIL out; camera.vector() is the label

Settings come from a model of a phone's auto-exposure, so they go together the way they do in real
photos: a scene brightness is drawn, then the phone keeps ISO low and the shutter at 1/30 s or
faster while it can, raises ISO up to its limit, and only then slows the shutter further. When
both are at their limits the photo comes out dark. A random metering error on top makes some shots
too dark or too bright. An optional overexposed share (`overexposed:` in the config) stands for a
brightly lit object, such as a label under a lamp, a screen or a patch of sun, metered against darker
surroundings: those shots come out 1-2.5 stops too bright with blown highlights. A share of images
(clean_fraction) is passed through untouched and labelled with the reference camera, so "a normal
photo" is a setting too.

The photo is rendered in linear light: brightness x 2^ev, motion blur as long as shake speed x
shutter time (random direction), grain whose strength grows with ISO (light-dependent shot noise
plus constant read noise), then back to sRGB and JPEG. Run it after cropping, at the size the model
sees, so blur and grain have the size the model will meet.

The label is (log2 ISO, log2 shutter seconds, ev): the settings the simulator chose. sim.flaws(camera)
turns them into VizWiz flags (BLR, DRK, BRT) by the thresholds in FLAW_THRESHOLDS. The strengths
in the config are first guesses until tuned against real ImageNet-ES photos.

Preview a photo under a range of scene brightnesses:

    python -m camawaremoe.data.camera_sim --preview photo.jpg
"""

import argparse
import io
import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

LABELS = ("log2_iso", "log2_shutter", "ev")
# Defaults for when a shot counts as blurred/dark/bright; a config can override them.
FLAW_THRESHOLDS = {"blur_px": 3.0, "dark_ev": -1.0, "bright_ev": 1.0}


@dataclass(frozen=True)
class Camera:
    iso: float
    shutter_s: float
    ev: float               # exposure relative to correct: -2 = 4x too dark
    clean: bool = False     # passed through untouched
    blur_px: float = 0.0    # motion blur length, pixels at 224 px across
    blur_angle: float = 0.0
    jpeg_quality: int = 95

    def vector(self):
        """The label the settings head learns: [log2 ISO, log2 shutter seconds, ev]."""
        return [math.log2(self.iso), math.log2(self.shutter_s), self.ev]

    def describe(self):
        if self.clean:
            return "clean"
        shutter = f"1/{round(1 / self.shutter_s)}" if self.shutter_s < 0.3 else f"{self.shutter_s:g}s"
        return f"ISO {round(self.iso)} {shutter} {self.ev:+.1f}EV"


class CameraSim:
    def __init__(self, cfg):
        self.cfg = cfg
        ref = cfg["reference"]
        self.reference = Camera(ref["iso"], ref["shutter_s"], ref["ev"], clean=True)

    def __call__(self, image, rng=None):
        """(rendered image, Camera). Without an rng each call draws fresh settings."""
        rng = rng or fresh_rng()
        camera = self.sample(rng)
        return self.render(image, camera, rng), camera

    # --- settings ---------------------------------------------------------------------------

    def sample(self, rng, scene_ev=None):
        """A Camera for a random scene (or the given scene brightness, EV at ISO 100)."""
        c = self.cfg
        if scene_ev is None:
            if rng.random() < c["clean_fraction"]:
                return self.reference
            scene_ev = rng.uniform(*c["scene_ev"])
        iso, shutter, ev = self.auto_exposure(scene_ev)
        ev = min(ev + rng.normal(0, c["metering_error_ev"]), 2.0)
        over = c.get("overexposed")   # only drawn when configured, so older configs give the same shots
        if over and rng.random() < over["p"]:
            ev = rng.uniform(*over["ev"])
        shake = c["shake_px_per_s"] * math.exp(rng.normal(0, c["shake_spread"]))
        return Camera(iso=iso, shutter_s=shutter, ev=ev, blur_px=shake * shutter,
                      blur_angle=rng.uniform(0, math.pi),
                      jpeg_quality=int(rng.integers(*c["jpeg_quality"], endpoint=True)))

    def auto_exposure(self, scene_ev):
        """(ISO, shutter, ev) a phone picks for a scene: ev < 0 once ISO and shutter are both maxed."""
        c = self.cfg
        (iso_min, iso_max), (t_min, t_max) = c["iso"], c["shutter_s"]
        need = 100 * c["aperture"] ** 2 / 2 ** scene_ev     # shutter x ISO for a correct exposure
        t = min(max(need / iso_min, t_min), c["handheld_shutter_s"])
        iso = min(max(need / t, iso_min), iso_max)
        t = min(max(need / iso, t_min), t_max)
        return iso, t, math.log2(t * iso / need)

    def flaws(self, camera):
        """The VizWiz flags a shot with these settings deserves: DRK, BRT, BLR (a clean shot: none)."""
        if camera.clean:
            return []
        t = {**FLAW_THRESHOLDS, **self.cfg.get("flaw_thresholds", {})}
        flaws = []
        if camera.blur_px > t["blur_px"]:
            flaws.append("BLR")
        if camera.ev < t["dark_ev"]:
            flaws.append("DRK")
        if camera.ev > t["bright_ev"]:
            flaws.append("BRT")
        return flaws

    # --- rendering --------------------------------------------------------------------------

    def render(self, image, camera, rng):
        """The photo as taken with `camera` (a clean camera returns it unchanged)."""
        if camera.clean:
            return image
        c = self.cfg
        x = srgb_to_linear(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
        x = x * 2 ** camera.ev
        x = motion_blur(x, camera.blur_px * max(x.shape[:2]) / 224, camera.blur_angle)
        gain = camera.iso / c["iso"][0]
        var = c["shot_noise"] * gain * np.clip(x, 0, None) + c["read_noise"] * gain ** 2
        x = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(var)
        out = Image.fromarray((linear_to_srgb(np.clip(x, 0, 1)) * 255 + 0.5).astype(np.uint8))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=camera.jpeg_quality)
        return Image.open(buf).convert("RGB")


def fresh_rng():
    """A generator seeded from torch, which DataLoader seeds differently in every worker."""
    return np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def motion_kernel(length, angle):
    """A normalised line kernel `length` pixels long at `angle` radians (anti-aliased)."""
    size = 2 * math.ceil(length / 2) + 1
    k = np.zeros((size, size), np.float32)
    mid = size // 2
    for s in np.linspace(-length / 2, length / 2, max(2, math.ceil(length) * 4)):
        x, y = mid + s * math.cos(angle), mid + s * math.sin(angle)
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= y0 + dy < size and 0 <= x0 + dx < size:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def motion_blur(x, length, angle):
    """Blur an HxWx3 float image along a line; under a pixel long leaves it as is."""
    if length < 1:
        return x
    k = torch.from_numpy(motion_kernel(length, angle))
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[:, None]   # 3x1xHxW
    pad = k.shape[0] // 2
    t = torch.nn.functional.pad(t, (pad, pad, pad, pad), mode="replicate")
    return torch.nn.functional.conv2d(t, k[None, None])[:, 0].numpy().transpose(1, 2, 0)


# --- preview ----------------------------------------------------------------------------------

def preview(sim, image, scenes, per_scene, size, seed):
    """A sheet: one row per scene brightness, the original first, then `per_scene` random shots."""
    from torchvision import transforms as T

    image = T.CenterCrop(size)(T.Resize(size)(image.convert("RGB")))
    font = ImageFont.load_default(size=13)
    cap, label_w = 34, 110
    sheet = Image.new("RGB", (label_w + size * (per_scene + 1), (size + cap) * len(scenes)), "white")
    draw = ImageDraw.Draw(sheet)
    rng = np.random.default_rng(seed)
    for row, scene in enumerate(scenes):
        y = row * (size + cap)
        draw.text((8, y + size // 2), f"scene EV {scene:g}", fill="black", font=font)
        sheet.paste(image, (label_w, y))
        draw.text((label_w + 4, y + size + 2), "original", fill="black", font=font)
        for col in range(per_scene):
            camera = sim.sample(rng, scene_ev=scene)
            x = label_w + (col + 1) * size
            sheet.paste(sim.render(image, camera, rng), (x, y))
            draw.text((x + 4, y + size + 2), camera.describe(), fill="black", font=font)
            draw.text((x + 4, y + size + 17), f"blur {camera.blur_px:.1f}px", fill="black", font=font)
    return sheet


def main():
    from ..utils.config import load_piece

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", required=True, help="a photo to render")
    p.add_argument("--sim", default="phone_v1", help="configs/sim/<name>.yaml (default: phone_v1)")
    p.add_argument("--scenes", type=float, nargs="+", default=[14, 10, 7, 5, 3],
                   help="scene brightnesses (EV at ISO 100) to show, one row each")
    p.add_argument("--per-scene", type=int, default=4)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output path (default: <photo>_camera_sim.jpg next to it)")
    args = p.parse_args()

    from pathlib import Path

    src = Path(args.preview)
    sim = CameraSim(load_piece("sim", args.sim))
    sheet = preview(sim, Image.open(src), args.scenes, args.per_scene, args.size, args.seed)
    dest = Path(args.out) if args.out else src.with_name(f"{src.stem}_camera_sim.jpg")
    sheet.save(dest, quality=92)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
