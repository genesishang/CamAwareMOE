import numpy as np
import pytest
from PIL import Image

from camawaremoe.data.corruptions import Corruptions, edge_point
from camawaremoe.utils.config import load_piece


@pytest.fixture
def cfg():
    return load_piece("corrupt", "vizwiz_v1")


def forced(cfg, **probs):
    """The config with each corruption's probability set (default: off)."""
    return Corruptions({**cfg, **{k: {**cfg[k], "p": probs.get(k, 0.0)} for k in ("framing", "occlusion", "rotation")}})


@pytest.fixture
def photo():
    """320x240, a different colour in each quadrant so crops and turns can be told apart."""
    x = np.zeros((240, 320, 3), np.uint8)
    x[:120, :160], x[:120, 160:], x[120:, :160], x[120:, 160:] = (200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0)
    return Image.fromarray(x)


def arr(image):
    return np.asarray(image, dtype=np.float32)


def test_same_seed_gives_the_same_result(cfg, photo):
    c = forced(cfg, framing=0.5, occlusion=0.5, rotation=0.5)
    a, fa = c(photo, np.random.default_rng(4))
    b, fb = c(photo, np.random.default_rng(4))
    assert fa == fb and np.array_equal(arr(a), arr(b))


def test_nothing_applied_leaves_the_photo_and_no_flags(cfg, photo):
    image, flaws = forced(cfg)(photo, np.random.default_rng(0))
    assert flaws == [] and image is photo


def test_all_forced_on_gives_every_flag_in_order(cfg, photo):
    _, flaws = forced(cfg, framing=1, occlusion=1, rotation=1)(photo, np.random.default_rng(0))
    assert flaws == ["FRM", "OBS", "ROT"]


def test_probabilities_are_roughly_kept(cfg, photo):
    c = Corruptions(cfg)
    small = photo.resize((40, 30))
    rng = np.random.default_rng(0)
    counts = {"FRM": 0, "OBS": 0, "ROT": 0}
    for _ in range(1500):
        for f in c(small, rng)[1]:
            counts[f] += 1
    for key, flag in (("framing", "FRM"), ("occlusion", "OBS"), ("rotation", "ROT")):
        assert counts[flag] / 1500 == pytest.approx(cfg[key]["p"], abs=0.03)


def test_framing_keeps_the_configured_area_off_centre(cfg, photo):
    c = Corruptions(cfg)
    rng = np.random.default_rng(1)
    lo, hi = cfg["framing"]["keep"]
    for _ in range(20):
        crop = c.frame(photo, rng)
        share = crop.width * crop.height / (photo.width * photo.height)
        assert lo - 0.02 <= share <= hi + 0.02
        assert crop.width / crop.height == pytest.approx(photo.width / photo.height, abs=0.02)
        # Pushed against a side: the crop is not a centred one, so its quadrant colours are unbalanced.
        quadrants = ((200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0))
        counts = [np.all(arr(crop) == q, axis=-1).mean() for q in quadrants]
        assert max(counts) - min(counts) > 0.05


def test_rotation_turns_by_a_quarter_or_half(cfg, photo):
    c = Corruptions(cfg)
    rng = np.random.default_rng(2)
    sizes = {c.rotate(photo, rng).size for _ in range(30)}
    assert sizes == {(320, 240), (240, 320)}  # 180 keeps the shape, 90/270 swap it


def test_occlusion_covers_part_of_the_photo_from_an_edge(cfg):
    flat = Image.new("RGB", (224, 224), (0, 120, 255))
    c = Corruptions(cfg)
    rng = np.random.default_rng(3)
    for _ in range(10):
        changed = np.abs(arr(c.occlude(flat, rng)) - arr(flat)).sum(-1) > 30
        assert 0.01 < changed.mean() < 0.6
        border = np.concatenate([changed[0], changed[-1], changed[:, 0], changed[:, -1]])
        assert border.any()  # it comes in from outside the frame


def test_edge_point_is_on_the_border():
    rng = np.random.default_rng(0)
    for _ in range(100):
        x, y = edge_point(rng, 50, 30)
        assert x in (0, 50) or y in (0, 30)
