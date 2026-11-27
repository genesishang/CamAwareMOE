import numpy as np

from camawaremoe.generation.check_resnet import summarize, true_class_ranks


def test_true_class_ranks():
    logits = np.array([[0.1, 0.9, 0.5],   # true 1: best -> rank 1
                       [0.8, 0.1, 0.5]])  # true 1: worst -> rank 3
    assert true_class_ranks(logits, [1, 1]).tolist() == [1, 3]


def test_summarize():
    stats = summarize([("pot", 1), ("pot", 7), ("pot", 3), ("lion", 2)])
    assert stats["pot"] == {"n": 3, "top1": 1 / 3, "top5": 2 / 3}
    assert stats["lion"] == {"n": 1, "top1": 0.0, "top5": 1.0}
