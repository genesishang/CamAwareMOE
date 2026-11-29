"""Camera settings as the generator's condition vector.

ImageNet-ES param_control photos have a known ISO, shutter and aperture
(camawaremoe.data.imagenet_es reads them from the settings tables); auto_exposure photos don't.
A camera is a dict {mode, light, iso, shutter_s, aperture}, the same fields ImageNet-ES rows have.
The generator's condition:

    param_control  log ISO, log shutter, log aperture, exposure, light, auto flag 0
    auto_exposure  zeros except the light, auto flag 1

Values are scaled to [-1, 1] over the es-val grid (the one the GAN trains on). Light: l1 is lights
on (+1), l5 lights off (-1); generation.gan.check_pairs measures it (mean brightness l1 0.433 vs
l5 0.341 on the real data).
"""

import math
from functools import cache

import numpy as np

from camawaremoe.data.imagenet_es import camera_settings

META_DIM = 5               # log ISO, log shutter, log aperture, exposure, light
COND_DIM = META_DIM + 1    # + auto-exposure flag
LIGHTS = ("l1", "l5")


@cache
def grid():
    """The es-val settings: {"iso": [...], "shutter_s": [...], "aperture": [...]}, each sorted."""
    table = camera_settings("es-val").values()
    return {k: sorted({s[k] for s in table}) for k in ("iso", "shutter_s", "aperture")}


@cache
def _ranges():
    table = camera_settings("es-val").values()

    def span(values):
        return min(values), max(values)

    return {"iso": span([math.log2(s["iso"]) for s in table]),
            "shutter_s": span([math.log2(s["shutter_s"]) for s in table]),
            "aperture": span([math.log2(s["aperture"]) for s in table]),
            "exposure": span([s["log2_exposure"] for s in table])}


def _scale(x, span):
    lo, hi = span
    return 2 * (x - lo) / (hi - lo) - 1


def light_code(light):
    return 1.0 if str(light) == "l1" else -1.0


def encode(iso, shutter_s, aperture, light):
    """Settings vector (META_DIM,), roughly [-1, 1] (es-test values can land slightly outside)."""
    r = _ranges()
    return np.array([
        _scale(math.log2(iso), r["iso"]),
        _scale(math.log2(shutter_s), r["shutter_s"]),
        _scale(math.log2(aperture), r["aperture"]),
        _scale(math.log2(shutter_s * iso / aperture ** 2), r["exposure"]),
        light_code(light),
    ], dtype=np.float32)


def condition(camera):
    """The generator's condition (COND_DIM,) for a camera dict."""
    if camera["mode"] == "auto_exposure":
        v = np.zeros(META_DIM, np.float32)
        v[4] = light_code(camera["light"])
        return np.append(v, np.float32(1.0))
    return np.append(encode(camera["iso"], camera["shutter_s"], camera["aperture"], camera["light"]),
                     np.float32(0.0))


def sample_camera(rng, how="mix", p_auto=0.25):
    """A camera to generate with. how: grid (an es-val setting), uniform (log-uniform within the es-val
    ranges), auto (auto-exposure style, no settings) or mix (auto with probability p_auto, else grid)."""
    g = grid()
    light = rng.choice(LIGHTS)
    if how == "auto" or (how == "mix" and rng.random() < p_auto):
        return {"mode": "auto_exposure", "light": light, "iso": None, "shutter_s": None, "aperture": None}
    if how == "uniform":
        def pick(values):
            return 2 ** rng.uniform(math.log2(min(values)), math.log2(max(values)))
    elif how in ("grid", "mix"):
        pick = rng.choice
    else:
        raise ValueError(f"unknown settings {how!r}: use grid, uniform, auto or mix")
    return {"mode": "param_control", "light": light, "iso": pick(g["iso"]), "shutter_s": pick(g["shutter_s"]),
            "aperture": pick(g["aperture"])}
