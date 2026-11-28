import math

import numpy as np
import pytest
from PIL import Image

from camawaremoe.data.camera_sim import Camera, CameraSim, motion_kernel
from camawaremoe.utils.config import load_piece


@pytest.fixture
def sim():
    return CameraSim(load_piece("sim", "phone_v1"))


@pytest.fixture
def photo():
    """A 224 px photo with edges (stripes), mid-grey on average."""
    x = np.zeros((224, 224, 3), np.uint8)
    x[:, ::16] = 200
    x[:, 1::16] = 200
    x += 60
    return Image.fromarray(x)


def arr(image):
    return np.asarray(image, dtype=np.float32)


def at(sim, **kw):
    """A Camera with no blur and best JPEG unless asked, so one effect can be checked at a time."""
    base = {"iso": 50, "shutter_s": 1 / 250, "ev": 0.0, "blur_px": 0.0, "jpeg_quality": 100}
    return Camera(**{**base, **kw})


def test_same_seed_gives_the_same_shot(sim, photo):
    a, cam_a = sim(photo, np.random.default_rng(3))
    b, cam_b = sim(photo, np.random.default_rng(3))
    assert cam_a == cam_b
    assert np.array_equal(arr(a), arr(b))


def test_clean_camera_returns_the_photo_untouched(sim, photo):
    assert sim.render(photo, sim.reference, np.random.default_rng(0)) is photo
    assert sim.reference.vector() == [math.log2(50), math.log2(0.004), 0.0]


def test_clean_fraction_is_roughly_kept(sim):
    rng = np.random.default_rng(0)
    clean = sum(sim.sample(rng).clean for _ in range(2000)) / 2000
    assert clean == pytest.approx(sim.cfg["clean_fraction"], abs=0.04)


def test_lower_ev_is_darker(sim, photo):
    rng = np.random.default_rng(0)
    means = [arr(sim.render(photo, at(sim, ev=ev), rng)).mean() for ev in (0, -1, -3)]
    assert means[0] > means[1] > means[2]


def test_higher_iso_is_noisier(sim):
    flat = Image.new("RGB", (224, 224), (90, 90, 90))
    rng = np.random.default_rng(0)
    stds = [arr(sim.render(flat, at(sim, iso=iso), rng)).std() for iso in (50, 800, 6400)]
    assert stds[0] < stds[1] < stds[2]


def test_slower_shutter_blurs_more(sim, photo):
    rng = np.random.default_rng(0)
    sharp = [np.abs(np.diff(arr(sim.render(photo, at(sim, blur_px=b, blur_angle=0.0), rng)), axis=1)).mean()
             for b in (0, 4, 12)]
    assert sharp[0] > sharp[1] > sharp[2]


def test_motion_kernel_is_normalised_and_along_its_angle():
    k = motion_kernel(9, 0.0)
    assert k.sum() == pytest.approx(1.0)
    assert k[k.shape[0] // 2].sum() > 0.95  # horizontal line: nearly all weight in the middle row


def test_auto_exposure_follows_a_phone(sim):
    c = sim.cfg
    # Daylight: lowest ISO, fast shutter, correctly exposed.
    iso, t, ev = sim.auto_exposure(14)
    assert iso == c["iso"][0] and t < c["handheld_shutter_s"] and ev == pytest.approx(0)
    # Dim room: shutter held at 1/30 s, ISO raised instead.
    iso, t, ev = sim.auto_exposure(3)
    assert t == c["handheld_shutter_s"] and c["iso"][0] < iso < c["iso"][1] and ev == pytest.approx(0)
    # Near dark: both at their limits, so the photo comes out dark.
    iso, t, ev = sim.auto_exposure(-4)
    assert iso == c["iso"][1] and t == c["shutter_s"][1] and ev < -2


def test_sampled_settings_stay_within_the_phone_limits(sim):
    c = sim.cfg
    rng = np.random.default_rng(1)
    for _ in range(500):
        cam = sim.sample(rng)
        assert c["iso"][0] <= cam.iso <= c["iso"][1]
        assert c["shutter_s"][0] <= cam.shutter_s <= c["shutter_s"][1]
        assert cam.ev <= 2.0
        assert c["jpeg_quality"][0] <= cam.jpeg_quality <= c["jpeg_quality"][1]
        assert len(cam.vector()) == 3


def test_flaws_follow_the_settings(sim):
    assert sim.flaws(sim.reference) == []
    assert sim.flaws(at(sim)) == []
    assert sim.flaws(at(sim, ev=-2.0)) == ["DRK"]
    assert sim.flaws(at(sim, ev=1.5, blur_px=8.0)) == ["BLR", "BRT"]


def test_v2_adds_overexposed_shots_and_v1_is_unchanged(sim):
    v2 = CameraSim(load_piece("sim", "phone_v2"))
    rng = np.random.default_rng(0)
    shots = [v2.sample(rng) for _ in range(4000)]
    dirty = [c for c in shots if not c.clean]
    bright = sum("BRT" in v2.flaws(c) for c in dirty) / len(dirty)
    assert bright == pytest.approx(v2.cfg["overexposed"]["p"], abs=0.025)
    assert max(c.ev for c in dirty) <= v2.cfg["overexposed"]["ev"][1]
    # v1 has no overexposed key, so it draws exactly the shots it always did.
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    v1_again = CameraSim({k: v for k, v in v2.cfg.items() if k != "overexposed"})
    assert [sim.sample(a) for _ in range(50)] == [v1_again.sample(b) for _ in range(50)]

