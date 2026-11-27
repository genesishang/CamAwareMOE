import hashlib
import json
import random
from collections import Counter

import pytest

from camawaremoe.classes import load_classes
from camawaremoe.generation.common import load_generation_config
from camawaremoe.generation.manifest import build_manifest
from camawaremoe.generation.prompts import SETTINGS, build_prompt_v2

# Fingerprints of the v1 manifests (configs/generate/schnell.yaml) used by the run that is already
# generating. If these change, that run can no longer resume: v1 prompts must never change.
V1_PILOT_SHA256 = "77b1c8e0112d534187b7260fbe9d9e1347d280b93a118d442fc14f9aabd0f285"
V1_FULL_SHA256 = "fb6423fa8ad144d935d89bdd343ae763d9d178689861403312161ad19eee0b88"
# Same for the v2 manifests (configs/generate/schnell_v2.yaml).
V2_PILOT_SHA256 = "de3de553cccf2b1f0bba9fdbdc7ce95bb532d2b3c6a0778651171f4d2349df56"
V2_FULL_SHA256 = "b445d0376cdda5fb2e7586ae757256ddb47e32691a29d5dc9d6a566a53d57fc6"


def _sha(rows):
    return hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest()


@pytest.mark.parametrize("pilot, expected", [(True, V1_PILOT_SHA256), (False, V1_FULL_SHA256)])
def test_v1_manifest_is_unchanged(pilot, expected):
    assert _sha(build_manifest(load_generation_config("configs/generate/schnell.yaml"), pilot)) == expected


@pytest.mark.parametrize("pilot, expected", [(True, V2_PILOT_SHA256), (False, V2_FULL_SHA256)])
def test_v2_manifest_is_unchanged(pilot, expected):
    assert _sha(build_manifest(load_generation_config("configs/generate/schnell_v2.yaml"), pilot)) == expected


def _variants(cls):
    d = cls["detail"]
    for v in d if isinstance(d, list) else [d]:
        yield (v["text"], v["settings"]) if isinstance(v, dict) else (v, cls["settings"])


def test_every_class_has_detail_and_known_settings():
    for cls in load_classes():
        for text, keys in _variants(cls):
            assert text and text[0].isupper(), cls["name"]
            assert all(k in SETTINGS for k in keys), (cls["name"], keys)
            # Scenes and people bring their own context; everything else needs somewhere to be.
            assert keys or cls["category"] in ("scene", "person"), cls["name"]


def test_v2_prompts_lead_with_the_object_in_a_fitting_place():
    rooms = {p for s in SETTINGS.values() for p in s["room"]}
    for cls in load_classes():
        rng = random.Random(cls["imagenet_idx"])
        texts = [t for t, _ in _variants(cls)]
        for _ in range(30):
            prompt, parts = build_prompt_v2(cls, rng)
            assert parts["version"] == 2 and prompt.endswith(".")
            if cls["category"] in ("handheld", "household", "clothing", "food"):
                assert any(prompt.startswith(t) for t in texts), prompt
            if cls["category"] == "household":
                assert parts["setting"] in rooms, prompt  # large things go in rooms, not on counters


def test_v2_animals_are_mostly_real():
    lion = next(c for c in load_classes() if c["name"] == "lion")
    rng = random.Random(0)
    forms = Counter(build_prompt_v2(lion, rng)[1]["composition"] == "real" for _ in range(2000))
    assert 0.55 < forms[True] / 2000 < 0.65


def test_v2_manifest(tmp_path):
    cfg = load_generation_config("configs/generate/schnell_v2.yaml")
    cfg["output_dir"] = str(tmp_path)
    rows = build_manifest(cfg, pilot=False)
    assert rows == build_manifest(cfg, pilot=False)  # deterministic
    assert len(rows) == 115000 and len({r["id"] for r in rows}) == 115000
    assert all(r["prompt_parts"]["version"] == 2 for r in rows[:500])
    assert {r["class"] for r in build_manifest(cfg, pilot=True)} == set(cfg["pilot"]["classes"])


def test_v3_settings_fit_the_class():
    """Only a bee sits on a flower; clothing and guitars aren't put on a bedside table."""
    from camawaremoe.generation.prompts import build_prompt_v3

    for cls in load_classes():
        rng = random.Random(cls["imagenet_idx"])
        settings = {build_prompt_v3(cls, rng)[1]["setting"] for _ in range(300)}
        if cls["name"] != "bee":
            assert "on a flower in a garden" not in settings, cls["name"]
        if cls["category"] == "clothing" or "guitar" in cls["name"]:
            assert "on a bedside table" not in settings, cls["name"]
    bee = next(c for c in load_classes() if c["name"] == "bee")
    rng = random.Random(0)
    assert any(build_prompt_v3(bee, rng)[1]["setting"] == "on a flower in a garden" for _ in range(300))
