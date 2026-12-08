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

from .common import CAMERA_JSON, FLAW_JSON, FLAW_JSON_V2, FLAW_JSON_V3

FLAWS = ["dark", "bright", "blur", "framing", "rotation", "obscured"]
# Flaws that move or cover the object but leave its colours and sharpness alone
# (safe to add on top of images that are already damaged).
GEOMETRIC_FLAWS = ["framing", "rotation", "obscured"]

# How often each flaw appears in the VizWiz-Classification photos we test on (from their quality labels).
# DERIVED FROM THE VIZWIZ TEST PHOTOS: never use them. Kept only as a record; random_flaw refuses
# weights="vizwiz". Flaw statistics come from the fit split instead (baselines.flaw_split, calibrate_flaws).
VIZWIZ_COUNTS = {"framing": 950, "blur": 672, "rotation": 273,
                 "dark": 78, "bright": 65, "obscured": 46}
VIZWIZ_CLEAN = 598  # photos with no flaw label (test-derived too: unused)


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
# Version 1 of the six flaws (used for every result up to Dec 7, 2026; kept so those runs can be
# reproduced: set "version": 1 in configs/baselines/flaw_model.json). `s` is severity in [0, 1].
# --------------------------------------------------------------------------
def flaw_v1_dark(img, rng, s):
    """Under-exposed: much less light, plus the sensor noise that comes with it."""
    lin = srgb_to_linear(to_float(img))
    gain = lerp(s, [0, 1], [0.35, 0.06])          # fraction of the light kept
    lin = lin * gain
    noise = lerp(s, [0, 1], [0.004, 0.015])
    lin = lin + noise * sensor_noise(rng, lin.shape) * np.sqrt(np.maximum(lin, 1e-4) / 0.05 + 0.2)
    return to_pil(linear_to_srgb(lin))


def flaw_v1_bright(img, rng, s):
    """Over-exposed: too much light, highlights wash out to white."""
    lin = srgb_to_linear(to_float(img))
    gain = lerp(s, [0, 1], [3.0, 14.0])
    flare = lerp(s, [0, 1], [0.0, 0.15])           # haze that lowers contrast
    lin = lin * gain + flare
    return to_pil(linear_to_srgb(lin))


def flaw_v1_blur(img, rng, s):
    """Blurry: hand-shake (motion) blur or out-of-focus blur."""
    size = min(img.size)
    if rng.random() < 0.6:
        length = lerp(s, [0, 1], [0.06, 0.20]) * size
        return to_pil(motion_blur(to_float(img), length, rng.uniform(0, 180)))
    radius = lerp(s, [0, 1], [0.02, 0.06]) * size
    return defocus_blur(img, radius)


def flaw_v1_framing(img, rng, s):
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


def flaw_v1_rotation(img, rng, s):
    """Wrong orientation: turned sideways/upside down, or tilted."""
    if rng.random() < 0.7:
        return img.rotate(int(rng.choice([90, 180, 270])))
    angle = lerp(s, [0, 1], [15, 45]) * rng.choice([-1, 1])
    fill = tuple(int(c) for c in np.asarray(img.convert("RGB")).reshape(-1, 3).mean(0))
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=fill)


SKIN_V1 = [(224, 172, 140), (198, 134, 99), (141, 85, 54), (241, 194, 163), (90, 60, 45)]


def flaw_v1_obscured(img, rng, s):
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
    color = np.array(SKIN_V1[rng.integers(len(SKIN_V1))], dtype=np.float32) / 255
    shade = rng.uniform(0.35, 0.9)                       # fingers over a lens look dark
    finger = np.ones((h, w, 3), np.float32) * color * shade
    # A little shading so it is not a flat color.
    yy, xx = np.mgrid[0:h, 0:w]
    finger *= (0.85 + 0.15 * np.cos((xx - cx) / w * 3) * np.cos((yy - cy) / h * 3))[..., None]
    m = np.asarray(mask, np.float32)[..., None] / 255
    return to_pil(to_float(img) * (1 - m) + finger * m)



# --------------------------------------------------------------------------
# The six flaws (version 2). `s` is severity in [0, 1]; each maps it onto a range from FLAWS_MODEL.
#
# Version 1 was checked against real VizWiz photos with the same quality labels (baselines/flaw_check.py)
# and most flaws were too strong or looked wrong: whole-photo overexposure where VizWiz "bright" is
# usually one blown-out area, blur far stronger than real blur, framing that blurred the photo by
# enlarging a small crop, and small dark-brown fingers where real ones are big, close and pinkish.
# Version 2 changes how bright (a blown-out light with a glow, the rest of the photo darker, as the camera
# exposes for the light), framing and obscured are made, softens dark photos (real ones are much less sharp),
# and takes the strength ranges of dark, bright and blur from python -m baselines.calibrate_flaws (fitted on
# VizWiz photos that are not in our VizWiz test set).
# --------------------------------------------------------------------------
@dataclass
class FlawModel:
    """Strength ranges of the six flaws: (value at s = 0, value at s = 1), and how they are drawn.

    Every field added after version 2 defaults to what version 2 did, so configs/baselines/flaw_model_v2.json
    (which lacks them) still gives exactly version 2."""
    version: int = 2
    dark_light: tuple = (0.55, 0.12)       # fraction of the light kept
    dark_noise: tuple = (0.004, 0.012)     # sensor grain
    dark_soften: tuple = (0.003, 0.01)     # phone noise reduction / low-light shake: blur radius, fraction of width
    bright_gain: tuple = (1.0, 0.7)        # the rest of the photo; < 1 when the camera exposes for the light
    bright_patch: tuple = (0.01, 0.06)     # share of the photo blown out by a lamp, window, screen or glare
    bright_glow: tuple = (0.1, 0.6)        # glow (bloom) around the light
    bright_haze: tuple = (0.0, 0.08)       # stray light that lowers contrast
    blur_motion: tuple = (0.025, 0.09)     # hand-shake streak, fraction of the width
    blur_defocus: tuple = (0.008, 0.03)    # out-of-focus blur radius, fraction of the width
    blur_motion_share: float = 0.6         # share of blurry photos with hand-shake (the rest out of focus)
    blur_grain: tuple = (0.0, 0.0)         # sensor grain added after the blur (sRGB std)
    framing_shift: tuple = (0.22, 0.5)     # how far the object moves out of the frame
    framing_zoom: tuple = (1.0, 1.2)       # a little closer, so it is cut off, without much enlarging
    framing_style: str = "shift"           # shift | surface | close | plain (see flaw_framing)
    framing_close: tuple = (1.25, 1.6)     # style close: zoom of the off-centre crop
    obscured_cover: tuple = (0.18, 0.5)    # share of the lens a finger covers
    obscured_light: tuple = (0.75, 1.25)   # the finger's brightness is uniform in this range ...
    obscured_scene: tuple = (0.65, 0.7)    # ... times (a + b x the photo's mean brightness)
    obscured_edge: tuple = (0.55, 0.75)    # shading: base + gain x thinness toward the edge (lit through)
    obscured_noise: float = 0.003          # grain on the finger
    obscured_palette: str = "skin"         # skin | lit (SKIN or SKIN_LIT)
    obscured_sat: float = 1.0              # saturation of the finger colour (1 = as in the palette)
    rotation_tilt: tuple = (15.0, 45.0)    # tilt in degrees (the rotations that aren't 90/180/270)
    rotation_right: float = 0.7            # share of rotations by 90/180/270 (the rest tilted)
    obscured_blur: tuple = (0.07, 0.12)    # edge softness of the finger: blur radius, fraction of width (uniform)
    p_second: float = 0.0                  # chance a flawed photo gets a second flaw (counted on the fit split)
    pair_weights: dict = field(default_factory=dict)   # "blur+framing": how often that pair occurs (fit split)
    p_scene: float = 0.0                   # chance a flawed photo is first pasted into a real scene (baselines.scene)
    scene_flaws: tuple = ("dark", "bright", "blur", "framing", "rotation", "obscured")   # ... if its flaw is in here
    scene_scale: tuple = (0.6, 0.9)        # object width / photo width (uniform)
    scene_shift: float = 0.15              # object centre moves up to this share of the width from the middle
    scene_match: float = 0.5               # how far the object's colour moves toward the background's (0 = none)
    scene_crop: tuple = (0.4, 1.0)         # background crop, share of the background photo's side (uniform)


def load_flaw_model(path=FLAW_JSON):
    """The FlawModel from configs/baselines/flaw_model.json (written by calibrate_flaws), or the defaults."""
    path = Path(path)
    if not path.exists():
        return FlawModel()
    data = json.loads(path.read_text())
    data = data.get("constants", data)
    names = {f.name for f in fields(FlawModel)}
    return FlawModel(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in names})


def flaw_model_of(version):
    """Version 1 (built in), 2 or 3 (configs/baselines/flaw_model_v<k>.json) or 4 (flaw_model.json), checked."""
    if version == 1:
        return FlawModel(version=1)
    path = {2: FLAW_JSON_V2, 3: FLAW_JSON_V3}.get(version, FLAW_JSON)
    fm = load_flaw_model(path)
    if fm.version != version:
        raise SystemExit(f"flaw version {version}, but {path} says version {fm.version}")
    return fm


def flaw_model_dict(fm):
    """A FlawModel as JSON-ready values (tuples as lists)."""
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(fm).items()}


def _r(s, pair):
    return lerp(s, [0, 1], list(pair))


def soft_blob(w, h, cx, cy, rx, ry, blur, angle=0.0):
    """A soft-edged ellipse mask in [0, 1]."""
    mask = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(mask).ellipse((2 * (cx - rx) + w / 2, 2 * (cy - ry) + h / 2,
                                  2 * (cx + rx) + w / 2, 2 * (cy + ry) + h / 2), fill=255)
    if angle:
        mask = mask.rotate(angle, center=(2 * cx + w / 2, 2 * cy + h / 2))
    mask = mask.crop((w // 2, h // 2, w // 2 + w * 2, h // 2 + h * 2)).resize((w, h), Image.BILINEAR)
    mask = mask.filter(ImageFilter.GaussianBlur(float(max(blur, 0.1))))   # a numpy float breaks Pillow
    return np.asarray(mask, np.float32)[..., None] / 255


def flaw_dark(img, rng, s, fm=None):
    """Under-exposed: less light and sensor grain, then softened the way a phone's noise reduction (and a
    shaky long exposure) softens low-light photos: real dark VizWiz photos are much less sharp than clean ones."""
    fm = fm or FLAWS_MODEL
    lin = srgb_to_linear(to_float(img)) * _r(s, fm.dark_light)
    noise = _r(s, fm.dark_noise)
    lin = lin + noise * sensor_noise(rng, lin.shape) * np.sqrt(np.maximum(lin, 1e-4) / 0.05 + 0.2)
    out = to_pil(linear_to_srgb(lin))
    radius = _r(s, fm.dark_soften) * min(img.size)
    return out.filter(ImageFilter.GaussianBlur(radius)) if radius > 0.05 else out


def flaw_bright(img, rng, s, fm=None):
    """Over-exposed: a light source or glare (a lamp, a window, a screen, a reflection) is blown out to white
    with a glow around it, and the camera, exposing for it, leaves the rest of the photo normal or darker.
    That is what most VizWiz "bright" photos look like: on average they are no brighter than clean ones."""
    fm = fm or FLAWS_MODEL
    w, h = img.size
    lin = srgb_to_linear(to_float(img)) * _r(s, fm.bright_gain)
    cover = _r(s, fm.bright_patch)
    # The light source sits near an edge or corner more often than in the middle.
    cx, cy = (rng.choice([rng.uniform(-0.05, 0.3), rng.uniform(0.7, 1.05), rng.uniform(0.3, 0.7)], p=[0.35, 0.35, 0.3])
              for _ in range(2))
    r = np.sqrt(cover / np.pi) * min(w, h)
    rx, ry, angle = r * rng.uniform(0.7, 1.4), r * rng.uniform(0.7, 1.4), rng.uniform(0, 180)
    core = soft_blob(w, h, cx * w, cy * h, rx, ry, blur=max(0.35 * r, 0.5), angle=angle)
    glow = soft_blob(w, h, cx * w, cy * h, 2.5 * rx, 2.5 * ry, blur=max(1.2 * r, 1.0), angle=angle)
    tint = np.clip(1 + rng.normal(0, 0.06, 3), 0.85, 1.1)             # slightly warm or cool light
    lin = lin * (1 - core) + core * rng.uniform(1.5, 4.0) * tint       # saturates to white in the core
    lin = lin + glow * _r(s, fm.bright_glow) * tint
    lin = lin + _r(s, fm.bright_haze) * (0.6 + 0.4 * glow)
    return to_pil(linear_to_srgb(lin))


def flaw_blur(img, rng, s, fm=None):
    """Blurry: hand-shake (motion) blur or out-of-focus blur, then optionally a little sensor grain."""
    fm = fm or FLAWS_MODEL
    size = min(img.size)
    if rng.random() < fm.blur_motion_share:
        out = motion_blur(to_float(img), _r(s, fm.blur_motion) * size, rng.uniform(0, 180))
    else:
        out = to_float(defocus_blur(img, _r(s, fm.blur_defocus) * size))
    grain = _r(s, fm.blur_grain)
    if grain > 0:
        out = out + grain * sensor_noise(rng, out.shape)
    return to_pil(out)


def flaw_framing(img, rng, s, fm=None):
    """Bad framing: the camera points past the object, so part of it is out of the frame and the rest of
    the photo is background. The photo is shifted (not cropped and enlarged, which blurred version 1), and the
    uncovered part is filled with background. fm.framing_style:
        shift    (version 2) a blurred, dimmed reflection of the scene
        surface  the colours at the photo's edge carried outward and smoothed, with low-frequency texture
        close    half the photos "too close" instead: an off-centre crop zoomed by framing_close, sharpened;
                 the other half shift
        plain    a plain wall or table: the colour of the uncovered edge, a soft light gradient, faint texture"""
    fm = fm or FLAWS_MODEL
    w, h = img.size
    style = fm.framing_style
    if style == "close" and rng.random() < 0.5:
        zoom = _r(s, fm.framing_close)
        cw, ch = int(round(w / zoom)), int(round(h / zoom))
        # toward an edge or corner, so the middle of the photo (usually the object) is cut
        x0 = int(round((w - cw) * rng.choice([rng.uniform(0, 0.15), rng.uniform(0.85, 1), rng.uniform(0, 1)])))
        y0 = int(round((h - ch) * rng.choice([rng.uniform(0, 0.15), rng.uniform(0.85, 1), rng.uniform(0, 1)])))
        out = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.LANCZOS)
        return out.filter(ImageFilter.UnsharpMask(radius=1, percent=int(40 * zoom), threshold=2))
    arr = to_float(img)
    zoom = _r(s, fm.framing_zoom)
    if zoom > 1.01:
        cw, ch = int(round(w / zoom)), int(round(h / zoom))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        arr = to_float(img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC))
    shift = _r(s, fm.framing_shift)
    corner = rng.random() < 0.3
    dx, dy = [(1, 1), (1, -1), (-1, 1), (-1, -1)][rng.integers(4)] if corner else \
        [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
    k = 0.7 if corner else 1.0                                          # a corner shift moves on both axes
    px, py = (int(round(shift * k * n * rng.uniform(0.8, 1.0))) for n in (w, h))
    pad = max(px, py) + 1
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge" if style == "surface" else "reflect")
    inside = np.zeros(padded.shape[:2] + (1,), np.float32)
    inside[pad:pad + h, pad:pad + w] = 1
    ph, pw = padded.shape[:2]
    if style == "surface":
        bg = to_float(to_pil(padded).filter(ImageFilter.GaussianBlur(min(w, h) * 0.2)))
        bg = (0.75 * bg + 0.25 * bg.reshape(-1, 3).mean(0)) * rng.uniform(0.8, 1.1)
        texture = np.asarray(Image.fromarray(rng.normal(0, 1, (6, 6)).astype(np.float32)).resize((pw, ph),
                                                                                                  Image.BICUBIC))
        bg = bg + 0.04 * texture[..., None] + rng.normal(0, 0.006, bg.shape)   # uneven light, fine grain
    elif style == "plain":
        # The colour of the edge the camera moved past, as a flat surface lit a little unevenly.
        strips = ([arr[:, -3:]] if dx > 0 else [arr[:, :3]] if dx < 0 else []) + \
            ([arr[-3:, :]] if dy > 0 else [arr[:3, :]] if dy < 0 else [])
        colour = np.concatenate([x.reshape(-1, 3) for x in strips]).mean(0) * rng.uniform(0.85, 1.05)
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:ph, 0:pw] / max(ph, pw) - 0.5
        light = 1 + rng.uniform(0.05, 0.2) * (np.cos(a) * xx + np.sin(a) * yy)
        texture = np.asarray(Image.fromarray(rng.normal(0, 1, (4, 4)).astype(np.float32)).resize((pw, ph),
                                                                                                  Image.BICUBIC))
        bg = colour * (light + 0.02 * texture)[..., None] + rng.normal(0, 0.006, (ph, pw, 3))
    else:
        # The reflected scene, blurred and pulled toward its mean colour so no mirrored object shows.
        bg = to_float(to_pil(padded).filter(ImageFilter.GaussianBlur(min(w, h) * 0.08)))
        bg = 0.7 * bg + 0.3 * bg.reshape(-1, 3).mean(0) * rng.uniform(0.8, 1.05)
        bg = bg + rng.normal(0, 0.012, bg.shape)                      # a little texture, like a real surface
    soft = min(w, h) * 0.06                                            # no hard edge between object and background
    inside = to_pil(np.repeat(inside, 3, 2)).filter(ImageFilter.GaussianBlur(soft))
    inside = np.asarray(inside, np.float32)[..., :1] / 255
    full = padded * inside + bg * (1 - inside)
    y0, x0 = pad + dy * py, pad + dx * px
    return to_pil(full[y0:y0 + h, x0:x0 + w])


def flaw_rotation(img, rng, s, fm=None):
    """Wrong orientation: turned sideways/upside down, or tilted."""
    fm = fm or FLAWS_MODEL
    if rng.random() < fm.rotation_right:
        return img.rotate(int(rng.choice([90, 180, 270])))
    angle = _r(s, fm.rotation_tilt) * rng.choice([-1, 1])
    fill = tuple(int(c) for c in np.asarray(img.convert("RGB")).reshape(-1, 3).mean(0))
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=fill)


# Fingertips right in front of a phone lens: very out of focus, and usually lit through, so pinkish to
# orange-red rather than the skin colour seen from afar.
SKIN = [(236, 178, 160), (226, 150, 128), (205, 128, 104), (244, 198, 180), (184, 112, 86), (150, 92, 70),
        (118, 74, 58), (232, 132, 104)]
# Brighter and more saturated: strongly lit through (obscured_palette = "lit").
SKIN_LIT = [(240, 160, 125), (232, 128, 96), (250, 186, 160), (214, 108, 78), (244, 140, 110), (190, 96, 70),
            (150, 80, 60), (236, 172, 150)]


def flaw_obscured(img, rng, s, fm=None):
    """Obscured: a fingertip close to the lens covers a big part of the photo, coming in from an edge or
    a corner, very out of focus and lit through (pink to red-orange, brighter at its thin edge)."""
    fm = fm or FLAWS_MODEL
    w, h = img.size
    cover = _r(s, fm.obscured_cover)
    corner = rng.random() < 0.45
    if corner:
        cx, cy = rng.choice([0, w]), rng.choice([0, h])
        r = np.sqrt(4 * cover / np.pi) * rng.uniform(0.9, 1.1)
        rx, ry = r * w * rng.uniform(0.8, 1.25), r * h * rng.uniform(0.8, 1.25)
    else:
        side = rng.integers(0, 4)
        cx = {0: 0, 1: w}.get(side, rng.uniform(0.25, 0.75) * w)
        cy = {2: 0, 3: h}.get(side, rng.uniform(0.25, 0.75) * h)
        depth, length = np.sqrt(cover) * 1.3, np.sqrt(cover) * 0.9
        rx, ry = (depth * w, length * h) if side in (0, 1) else (length * w, depth * h)
    blur, angle = min(w, h) * rng.uniform(*fm.obscured_blur), rng.uniform(-25, 25)
    m = soft_blob(w, h, cx, cy, rx, ry, blur, angle)
    for _ in range(3):                                   # shrink or grow until about `cover` of the photo is hidden
        share = float(m.mean())
        if share <= 0 or abs(share / cover - 1) < 0.15:
            break
        f = np.sqrt(cover / share)
        rx, ry = rx * f, ry * f
        m = soft_blob(w, h, cx, cy, rx, ry, blur, angle)
    scene = to_float(img).mean()
    palette = SKIN_LIT if fm.obscured_palette == "lit" else SKIN
    color = np.array(palette[rng.integers(len(palette))], np.float32) / 255
    if fm.obscured_sat != 1.0:
        color = np.clip(color.mean() + fm.obscured_sat * (color - color.mean()), 0, 1)
    a, b = fm.obscured_scene
    light = rng.uniform(*fm.obscured_light) * (a + b * scene)      # follows how bright the room is
    # Lit through: glowing toward the finger's thin edge, darker in its thick middle; smooth (far out of focus).
    edge = np.clip(1 - m, 0, 1) ** 0.5
    e0, e1 = fm.obscured_edge
    finger = color * light * (e0 + e1 * edge) + rng.normal(0, fm.obscured_noise, (h, w, 3))
    return to_pil(to_float(img) * (1 - m) + finger * m)


FLAWS_MODEL = load_flaw_model()


FLAW_FUNCS = {"dark": flaw_dark, "bright": flaw_bright, "blur": flaw_blur,
              "framing": flaw_framing, "rotation": flaw_rotation, "obscured": flaw_obscured}
FLAW_FUNCS_V1 = {"dark": flaw_v1_dark, "bright": flaw_v1_bright, "blur": flaw_v1_blur,
                 "framing": flaw_v1_framing, "rotation": flaw_v1_rotation, "obscured": flaw_v1_obscured}


def apply_flaw(img, flaw, rng, severity=None, fm=None):
    """Apply one named flaw. Severity in [0, 1]; random if not given. fm: a FlawModel (default: the one
    from configs/baselines/flaw_model.json); its version picks version 1 or 2 of the flaws."""
    s = rng.uniform(0, 1) if severity is None else severity
    fm = fm or FLAWS_MODEL
    if fm.version == 1:
        return FLAW_FUNCS_V1[flaw](img, rng, s)
    return FLAW_FUNCS[flaw](img, rng, s, fm)


def with_second(first, rng, fm=None, flaws=None):
    """[first], or [first, second] with chance fm.p_second, the second drawn by how often it occurs with the first
    (fm.pair_weights, counted on the fit split). Draws nothing when p_second is 0 (versions 1 and 2)."""
    fm = fm or FLAWS_MODEL
    flaws = FLAWS if flaws is None else flaws
    if fm.p_second <= 0 or rng.random() >= fm.p_second:
        return [first]
    others = [g for g in flaws if g != first]
    w = np.array([fm.pair_weights.get("+".join(sorted((first, g))), 0.0) for g in others], float)
    if w.sum() <= 0:
        return [first]
    return [first, others[rng.choice(len(others), p=w / w.sum())]]


def flaw_name(names):
    """The flaw column's name for one or two flaws: "blur", "blur+framing" (sorted)."""
    return "+".join(sorted(names))


def apply_flaws(img, names, rng, fm=None):
    """Apply several flaws: the geometric ones first (how the photo was aimed and covered), then dark / bright /
    blur (how the camera recorded it)."""
    order = sorted(names, key=lambda f: (0, GEOMETRIC_FLAWS.index(f)) if f in GEOMETRIC_FLAWS else (1, FLAWS.index(f)))
    for f in order:
        img = apply_flaw(img, f, rng, fm=fm)
    return img


def flawed_photo(img, first, rng, fm=None, flaws=None):
    """(image, names): with chance fm.p_scene (if `first` is in fm.scene_flaws) the object is first pasted into a
    real scene (baselines.scene), then `first` and maybe a second flaw (with_second). Draws nothing for the scene
    when p_scene is 0 (versions 1-3)."""
    fm = fm or FLAWS_MODEL
    if fm.p_scene > 0 and first in fm.scene_flaws and rng.random() < fm.p_scene:
        from .scene import in_scene
        img = in_scene(img, rng, fm)
    names = with_second(first, rng, fm, flaws)
    return apply_flaws(img, names, rng, fm), names


def random_flaw(img, rng, p_clean=0.2, weights="uniform", flaws=None, fm=None):
    """Leave the image clean with probability p_clean, else apply one flaw (each equally often), and with chance
    fm.p_second a second one (with_second); with chance fm.p_scene pasted into a real scene first (flawed_photo).

    flaws: pick only from these (default: all six). fm: a FlawModel for apply_flaw.
    weights="vizwiz" (VIZWIZ_COUNTS) is refused: those counts come from the VizWiz test photos.
    Returns (image, flaw_name), with flaw_name "clean" if nothing was applied, else e.g. "blur" or "blur+framing".
    """
    if weights != "uniform":
        raise ValueError(f"weights={weights!r}: only 'uniform' (VIZWIZ_COUNTS are VizWiz test-photo counts)")
    flaws = FLAWS if flaws is None else flaws
    if rng.random() < p_clean:
        return img, "clean"
    img, names = flawed_photo(img, flaws[rng.integers(len(flaws))], rng, fm, flaws)
    return img, flaw_name(names)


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
