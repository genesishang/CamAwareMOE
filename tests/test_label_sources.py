import numpy as np
import pytest
from PIL import Image

from camawaremoe.generation import label_sources as ls

CLASSES = [{"name": "cup", "imagenet_idx": 968}, {"name": "remote control", "imagenet_idx": 761},
           {"name": "lion", "imagenet_idx": 291}]


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_probabilities_are_a_softmax_that_favours_the_closest_class():
    text = unit(np.eye(3))
    emb = unit([[1, 0.1, 0], [0.2, 0.2, 0.2]])
    p = ls.probabilities(emb, text)
    assert p.sum(axis=1) == pytest.approx([1, 1])
    assert p[0].argmax() == 0 and p[0, 0] > 0.99   # clearly a cup
    assert p[1] == pytest.approx([1 / 3] * 3)      # no idea


def rows(n):
    return [{"id": f"s{i}", "file": f"images/s{i}.jpg", "split": "train"} for i in range(n)]


def test_label_rows_keeps_best_and_runner_up():
    probs = np.array([[0.7, 0.2, 0.1], [0.05, 0.15, 0.8]])
    labels = ls.label_rows(rows(2), probs, CLASSES)
    assert labels[0] == {"id": "s0", "file": "images/s0.jpg", "split": "train", "class": "cup", "imagenet_idx": 968,
                         "prob": 0.7, "second_class": "remote control", "second_prob": 0.2}
    assert (labels[1]["class"], labels[1]["second_class"]) == ("lion", "remote control")


def test_class_counts_and_summary_use_each_cut_off():
    labels = [{"class": "cup", "prob": 0.95}, {"class": "cup", "prob": 0.6}, {"class": "lion", "prob": 0.35}]
    counts = ls.class_counts(labels, CLASSES, thresholds=(0.3, 0.5, 0.9))
    assert counts == {"cup": [2, 2, 1], "remote control": [0, 0, 0], "lion": [1, 0, 0]}
    lines = ls.summary(labels, counts, thresholds=(0.3, 0.5, 0.9), minimums=(1, 2))
    assert lines[0] == "3 source photos scored against 3 classes."
    # cut-off 0.3: all 3 photos; 2 classes have >= 1, 1 class has >= 2; 1 class has none
    assert lines[4].split() == ["0.3", "3", "(100%)", "2", "1", "1"]
    assert lines[6].split() == ["0.9", "1", "(33%)", "1", "0", "2"]


def test_contact_sheet_shows_confident_photos_per_class(tmp_path):
    (tmp_path / "images").mkdir()
    for i in range(3):
        Image.new("RGB", (32, 32), (i * 80, 0, 0)).save(tmp_path / f"images/s{i}.jpg")
    labels = [{"file": f"images/s{i}.jpg", "class": c, "prob": p}
              for i, (c, p) in enumerate([("cup", 0.9), ("cup", 0.8), ("lion", 0.2)])]
    sheet = ls.contact_sheet(labels, tmp_path, threshold=0.5, per_class=4, thumb=32)
    assert sheet.size == (170 + 4 * 32, 32 + 16)   # one row: only cup is confident
    assert ls.contact_sheet(labels, tmp_path, threshold=0.95, per_class=4) is None
