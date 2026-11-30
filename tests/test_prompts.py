import hashlib
import json
import random

import pytest

import generation.manifest as manifest
from camawaremoe.classes import load_classes
from generation.common import load_generation_config
from generation.manifest import build_manifest
from generation.prompts import SETTINGS, build_prompt

# Fingerprints of the configs/generate/schnell_i2i.yaml manifests, with a fixed fake source pool in
# place of sources.jsonl. If these change, a run in progress can no longer resume: prompts, seeds,
# strengths and source dealing must never change.
I2I_PILOT_SHA256 = "2bf1370855a1b4def01bda77c837fce10960fe29be8833a2e0680d4cb862f474"
I2I_FULL_SHA256 = "a7826bbd1a791c10bdc444761a303ce150d0b1ffc6002f175d45c8ee740b01bb"
FAKE_SOURCES = [{"id": f"src{i}", "file": f"src{i}.jpg", "split": "train", "flaws": ["BLR"] if i % 2 else [],
                 "unrecognizable": i % 3 == 0} for i in range(97)]


def _sha(rows):
    return hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest()


@pytest.mark.parametrize("pilot, expected", [(True, I2I_PILOT_SHA256), (False, I2I_FULL_SHA256)])
def test_i2i_manifest_is_unchanged(monkeypatch, pilot, expected):
    monkeypatch.setattr(manifest, "load_sources", lambda cfg: FAKE_SOURCES)
    assert _sha(build_manifest(load_generation_config("configs/generate/schnell_i2i.yaml"), pilot)) == expected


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


def test_prompts_lead_with_the_object_and_leave_the_look_to_the_source():
    for cls in load_classes():
        rng = random.Random(cls["imagenet_idx"])
        texts = [t for t, _ in _variants(cls)]
        for _ in range(30):
            prompt, parts = build_prompt(cls, rng)
            assert parts["version"] == 3 and prompt.endswith(".")
            assert parts["camera"] is None and parts["lighting"] is None and "photo taken" not in prompt
            if cls["category"] in ("handheld", "household", "clothing", "food"):
                assert any(prompt.startswith(t) for t in texts), prompt


def test_settings_fit_the_class():
    """Only a bee sits on a flower; clothing and guitars aren't put on a bedside table."""
    for cls in load_classes():
        rng = random.Random(cls["imagenet_idx"])
        settings = {build_prompt(cls, rng)[1]["setting"] for _ in range(300)}
        if cls["name"] != "bee":
            assert "on a flower in a garden" not in settings, cls["name"]
        if cls["category"] == "clothing" or "guitar" in cls["name"]:
            assert "on a bedside table" not in settings, cls["name"]
    bee = next(c for c in load_classes() if c["name"] == "bee")
    rng = random.Random(0)
    assert any(build_prompt(bee, rng)[1]["setting"] == "on a flower in a garden" for _ in range(300))
