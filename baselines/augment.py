"""Systematic augmentation: hand-coded photo flaws and simulated camera settings.

Two kinds of damage, both applied to clean Tiny-ImageNet images:

1. Flaws, one per VizWiz quality label:
       dark, bright, blur, framing, rotation, obscured
   (VizWiz calls them DRK, BRT, BLR, FRM, ROT, OBS.)

2. Simulated camera settings. We pick ISO, shutter time and aperture inside
   the range ImageNet-ES used, then render what that camera would produce:
       exposure = ISO x shutter time / aperture^2  -> brightness
       higher ISO                                  -> more grain (noise)
       longer shutter                              -> more hand-shake blur
   The settings are returned with the image, so the MoE router can use them.

Everything works on PIL images and numpy only (no torch), so it is easy to
test and to reuse in any data loader. Every function takes a numpy random
generator `rng`, so results are repeatable with a fixed seed.

Quick look at the output:
    python -m baselines.preview
"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import CAMERA_JSON

FLAWS = ["dark", "bright", "blur", "framing", "rotation", "obscured"]
# Flaws that move or cover the object but leave its colours and sharpness alone
# (safe to add on top of images that are already damaged).
GEOMETRIC_FLAWS = ["framing", "rotation", "obscured"]

# How often each flaw appears in the VizWiz-Classification photos we use
# (from the quality labels). Used when weights="vizwiz". These are counted on
# the VizWiz *test* photos, so using them leaks test information: keep uniform.
VIZWIZ_COUNTS = {"framing": 950, "blur": 672, "rotation": 273,
                 "dark": 78, "bright": 65, "obscured": 46}
VIZWIZ_CLEAN = 598  # photos with no flaw label


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def lerp(s, ends, values):
    """Map severity s in [0, 1] onto the range values[0]..values[1]."""
    return float(np.interp(s, ends, values))


def to_float(img):
    """PIL image -> float array in [0, 1], shape (H, W, 3)."""
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def to_pil(arr):
    """Float array in [0, 1] -> PIL image (values outside are clipped)."""
    return Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))


def srgb_to_linear(x):
    """Undo the gamma curve so brightness can be scaled like light."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def sensor_noise(rng, shape, color_share=0.3):
    """Standard-normal noise that is mostly grey grain with some color speckle,
    like a real phone sensor after its processing."""
    grey = rng.normal(0, 1, shape[:2] + (1,))
    color = rng.normal(0, 1, shape)
    return np.sqrt(1 - color_share ** 2) * grey + color_share * color


def motion_blur(arr, length, angle_deg):
    """Average copies of the image shifted along a line (hand shake).

    length is in pixels; angle is the direction of the shake.
    """
    n = max(int(round(length)), 1)
    if n <= 1:
        return arr
    pad = n
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = arr.shape[:2]
    a = np.deg2rad(angle_deg)
    out = np.zeros_like(arr)
    for t in np.linspace(-(n - 1) / 2, (n - 1) / 2, n):
        dx, dy = int(round(t * np.cos(a))), int(round(t * np.sin(a)))
        out += padded[pad + dy: pad + dy + h, pad + dx: pad + dx + w]
    return out / n


def defocus_blur(img, radius):
    """Out-of-focus blur."""
    return img.filter(ImageFilter.GaussianBlur(radius))


# --------------------------------------------------------------------------
# The six flaws. `s` is severity in [0, 1]; each maps it to a range.
# --------------------------------------------------------------------------
def flaw_dark(img, rng, s):
    """Under-exposed: much less light, plus the sensor noise that comes with it."""
    lin = srgb_to_linear(to_float(img))
    gain = lerp(s, [0, 1], [0.35, 0.06])          # fraction of the light kept
    lin = lin * gain
    noise = lerp(s, [0, 1], [0.004, 0.015])
    lin = lin + noise * sensor_noise(rng, lin.shape) * np.sqrt(np.maximum(lin, 1e-4) / 0.05 + 0.2)
    return to_pil(linear_to_srgb(lin))


def flaw_bright(img, rng, s):
    """Over-exposed: too much light, highlights wash out to white."""
    lin = srgb_to_linear(to_float(img))
    gain = lerp(s, [0, 1], [3.0, 14.0])
    flare = lerp(s, [0, 1], [0.0, 0.15])           # haze that lowers contrast
    lin = lin * gain + flare
    return to_pil(linear_to_srgb(lin))


def flaw_blur(img, rng, s):
    """Blurry: hand-shake (motion) blur or out-of-focus blur."""
    size = min(img.size)
    if rng.random() < 0.6:
        length = lerp(s, [0, 1], [0.06, 0.20]) * size
        return to_pil(motion_blur(to_float(img), length, rng.uniform(0, 180)))
    radius = lerp(s, [0, 1], [0.02, 0.06]) * size
    return defocus_blur(img, radius)


def flaw_framing(img, rng, s):
    """Bad framing: the object is off-center and partly cut off."""
    w, h = img.size
    frac = lerp(s, [0, 1], [0.70, 0.45])           # crop size vs. the full image
    cw, ch = int(w * frac), int(h * frac)
    # Push the crop toward a random edge or corner, so part of the object
    # (usually in the middle) falls outside it.
    side = rng.integers(0, 4)
    jitter = rng.uniform(0, 1)
    if side == 0:  # left
        x0, y0 = 0, int(jitter * (h - ch))
    elif side == 1:  # right
        x0, y0 = w - cw, int(jitter * (h - ch))
    elif side == 2:  # top
        x0, y0 = int(jitter * (w - cw)), 0
    else:  # bottom
        x0, y0 = int(jitter * (w - cw)), h - ch
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)


def flaw_rotation(img, rng, s):
    """Wrong orientation: turned sideways/upside down, or tilted."""
    if rng.random() < 0.7:
        return img.rotate(int(rng.choice([90, 180, 270])))
    angle = lerp(s, [0, 1], [15, 45]) * rng.choice([-1, 1])
    fill = tuple(int(c) for c in np.asarray(img.convert("RGB")).reshape(-1, 3).mean(0))
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=fill)


SKIN = [(224, 172, 140), (198, 134, 99), (141, 85, 54), (241, 194, 163), (90, 60, 45)]


def flaw_obscured(img, rng, s):
    """Obscured: a finger (or similar) covers part of the lens."""
    w, h = img.size
    cover = lerp(s, [0, 1], [0.15, 0.35])          # share of the image covered
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    # A long blob coming in from a random edge, like a fingertip.
    rw, rh = w * np.sqrt(cover) * 0.6, h * np.sqrt(cover) * 1.05
    side = rng.integers(0, 4)
    cx = {0: 0, 1: w, 2: rng.uniform(0.2, 0.8) * w, 3: rng.uniform(0.2, 0.8) * w}[side]
    cy = {0: rng.uniform(0.2, 0.8) * h, 1: rng.uniform(0.2, 0.8) * h, 2: 0, 3: h}[side]
    if side in (0, 1):
        rw, rh = rh, rw
    draw.ellipse((cx - rw, cy - rh, cx + rw, cy + rh), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(min(w, h) * 0.04))   # finger is out of focus
    color = np.array(SKIN[rng.integers(len(SKIN))], dtype=np.float32) / 255
    shade = rng.uniform(0.35, 0.9)                       # fingers over a lens look dark
    finger = np.ones((h, w, 3), np.float32) * color * shade
    # A little shading so it is not a flat color.
    yy, xx = np.mgrid[0:h, 0:w]
    finger *= (0.85 + 0.15 * np.cos((xx - cx) / w * 3) * np.cos((yy - cy) / h * 3))[..., None]
    m = np.asarray(mask, np.float32)[..., None] / 255
    return to_pil(to_float(img) * (1 - m) + finger * m)


FLAW_FUNCS = {"dark": flaw_dark, "bright": flaw_bright, "blur": flaw_blur,
              "framing": flaw_framing, "rotation": flaw_rotation, "obscured": flaw_obscured}


def apply_flaw(img, flaw, rng, severity=None):
    """Apply one named flaw. Severity in [0, 1]; random if not given."""
    s = rng.uniform(0, 1) if severity is None else severity
    return FLAW_FUNCS[flaw](img, rng, s)


def random_flaw(img, rng, p_clean=0.2, weights="uniform", flaws=None):
    """Leave the image clean with probability p_clean, else apply one flaw.

    weights="uniform" picks each flaw equally often; "vizwiz" follows how
    often each flaw appears in the VizWiz photos (framing and blur dominate).
    flaws: pick only from these (default: all six).
    Returns (image, flaw_name), with flaw_name "clean" if nothing was applied.
    """
    flaws = FLAWS if flaws is None else flaws
    if rng.random() < p_clean:
        return img, "clean"
    if weights == "vizwiz":
        p = np.array([VIZWIZ_COUNTS[f] for f in flaws], float)
        flaw = flaws[rng.choice(len(flaws), p=p / p.sum())]
    else:
        flaw = flaws[rng.integers(len(flaws))]
    return apply_flaw(img, flaw, rng), flaw


# --------------------------------------------------------------------------
# Simulated camera settings
# --------------------------------------------------------------------------
# The manual settings grid used for ImageNet-ES's es-val photos (our training scenes).
ES_ISO = [200, 800, 3200, 12800]
ES_SHUTTER = [1 / 1250, 1 / 160, 1 / 20, 0.4]       # seconds
ES_APERTURE = [5.0, 8.0, 13.0, 20.0]                # f-number


@dataclass
class CameraModel:
    """Constants that turn settings into an image.

    The defaults below are first guesses. python -m baselines.calibrate fits
    them to real ImageNet-ES photos (training scenes only, at 64x64) and
    saves configs/baselines/camera_model.json, which this module loads if it
    exists (see load_camera_model / CAMERA).
    """
    ref_iso: float = 800.0
    ref_shutter: float = 1 / 160
    ref_aperture: float = 8.0
    exposure_power: float = 0.5   # 1.0 = physically linear; <1 squeezes ES's huge range
    shot_noise: float = 0.0015    # grain that grows with brightness and ISO
    read_noise: float = 0.003     # grain present even in the dark, grows with ISO
    shake_px_per_s: float = 0.6   # hand-shake blur length (fraction of image width) per second
    # Extra brightness (linear-light gain) per ImageNet-ES light condition:
    # l1 = room lights on, l5 = lights off. Simulated photos pick one at random.
    light_gain: dict = field(default_factory=lambda: {"l1": 1.0, "l5": 1.0})

    @property
    def ref_exposure(self):
        return exposure_value(self.ref_iso, self.ref_shutter, self.ref_aperture)


def load_camera_model(path=CAMERA_JSON):
    """The calibrated CameraModel from configs/baselines/camera_model.json, or the defaults."""
    path = Path(path)
    if not path.exists():
        return CameraModel()
    data = json.loads(path.read_text())
    data = data.get("constants", data)
    names = {f.name for f in fields(CameraModel)}
    return CameraModel(**{k: v for k, v in data.items() if k in names})


def camera_model_dict(cam):
    return asdict(cam)


def exposure_value(iso, shutter, aperture):
    """How much light the photo records: ISO x shutter time / aperture^2."""
    return iso * shutter / aperture ** 2


def sample_settings(rng, grid=False):
    """Random ISO, shutter time and aperture inside ImageNet-ES's range.

    grid=True picks exact grid values (like the real photos); otherwise
    values are spread smoothly (log-uniform) between the smallest and largest.
    """
    def pick(values):
        if grid:
            return float(values[rng.integers(len(values))])
        lo, hi = np.log(min(values)), np.log(max(values))
        return float(np.exp(rng.uniform(lo, hi)))
    return {"iso": pick(ES_ISO), "shutter": pick(ES_SHUTTER), "aperture": pick(ES_APERTURE)}


def simulate_camera(img, settings, rng, cam=None, light=None):
    """Render `img` as if taken with the given ISO / shutter / aperture.

    cam: a CameraModel (default: the calibrated one, CAMERA). light: "l1" or
    "l5" to use that light's brightness; None = no light adjustment.

    Order: hand-shake blur (from shutter time), brightness (from exposure),
    grain (from ISO and brightness), then clipping to the sensor's range.
    """
    cam = CAMERA if cam is None else cam
    iso, shutter, aperture = settings["iso"], settings["shutter"], settings["aperture"]
    arr = to_float(img)
    w = img.size[0]

    # 1. Blur: a longer shutter gives the hand more time to move.
    length = cam.shake_px_per_s * shutter * w * rng.uniform(0.5, 1.5)
    if length >= 1.5:
        arr = motion_blur(arr, length, rng.uniform(0, 180))

    # 2. Brightness, done in linear light like a real sensor.
    lin = srgb_to_linear(arr)
    gain = (exposure_value(iso, shutter, aperture) / cam.ref_exposure) ** cam.exposure_power
    if light is not None:
        gain *= cam.light_gain.get(light, 1.0)
    lin = lin * gain

    # 3. Grain: brighter pixels and higher ISO both add noise.
    iso_scale = iso / cam.ref_iso
    sigma = np.sqrt(cam.shot_noise * iso_scale * np.maximum(lin, 0) + cam.read_noise ** 2 * iso_scale)
    lin = lin + sensor_noise(rng, lin.shape) * sigma

    # 4. The sensor clips: dark goes to black, bright to white.
    out = to_pil(linear_to_srgb(lin))
    info = dict(settings)
    info["exposure"] = exposure_value(iso, shutter, aperture)
    info["light"] = light
    return out, info


def random_camera(img, rng, grid=False, cam=None):
    """Pick random settings (and a random light) and render the image with them."""
    cam = CAMERA if cam is None else cam
    settings = sample_settings(rng, grid)
    lights = sorted(cam.light_gain)
    light = lights[rng.integers(len(lights))] if lights else None
    return simulate_camera(img, settings, rng, cam, light)


# The camera model every caller uses by default: calibrated if the file exists.
CAMERA = load_camera_model()
