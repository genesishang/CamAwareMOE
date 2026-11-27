import random

from camawaremoe.classes import class_dir_name, imagenet_indices, load_classes
from camawaremoe.generation.prompts import build_prompt

CATEGORIES = {"handheld", "household", "clothing", "food", "animal", "scene", "vehicle", "person"}


def test_200_unique_classes():
    classes = load_classes()
    assert len(classes) == 200
    assert len(set(imagenet_indices())) == 200
    assert all(0 <= i < 1000 for i in imagenet_indices())
    assert len({c["clip_label"] for c in classes}) == 200
    assert len({class_dir_name(c) for c in classes}) == 200


def test_every_class_has_a_valid_category_and_prompt():
    for cls in load_classes():
        assert cls["category"] in CATEGORIES, cls["name"]
        prompt, parts = build_prompt(cls, random.Random(0))
        assert cls["description"] in prompt
        assert parts["category"] == cls["category"]


def test_wordnet_index_matches_class_order():
    from camawaremoe.classes import load_classes, wordnet_index

    idx = wordnet_index()
    assert len(idx) == 200
    for i, c in enumerate(load_classes()):
        assert idx[c["wordnet_id"]] == i
