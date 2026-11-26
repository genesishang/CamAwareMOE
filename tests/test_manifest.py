import math
from collections import Counter

from camawaremoe.generation.manifest import build_manifest


def test_manifest_is_deterministic(gen_cfg):
    assert build_manifest(gen_cfg, pilot=True) == build_manifest(gen_cfg, pilot=True)


def test_full_manifest_counts_and_ids(gen_cfg):
    rows = build_manifest(gen_cfg, pilot=False)
    per_class = math.ceil(gen_cfg["kept_per_class"] * gen_cfg["overgenerate_factor"])
    counts = Counter(r["imagenet_idx"] for r in rows)
    assert len(counts) == 200 and set(counts.values()) == {per_class}
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["image_path"] for r in rows}) == len(rows)


def test_classes_are_interleaved(gen_cfg):
    """The first 200 rows cover every class once, so a partial run stays balanced."""
    rows = build_manifest(gen_cfg, pilot=False)
    assert len({r["imagenet_idx"] for r in rows[:200]}) == 200


def test_pilot_uses_configured_classes(gen_cfg):
    rows = build_manifest(gen_cfg, pilot=True)
    assert {r["class"] for r in rows} == set(gen_cfg["pilot"]["classes"])
    assert len(rows) == len(gen_cfg["pilot"]["classes"]) * gen_cfg["pilot"]["per_class"]
