import numpy as np

from camawaremoe.generation.filter import select


def unit(*x):
    a = np.array(x, np.float32)
    return a / np.linalg.norm(a)


def test_select_rank_duplicate_and_quota():
    text = np.eye(4, dtype=np.float32)  # 4 classes; true class is 0
    emb = np.stack([
        unit(1, .1, 0, 0),    # best: kept
        unit(1, .1, 0, 0),    # identical to the first: near-duplicate
        unit(1, 0, .5, .2),   # distinct: kept (quota 2 reached)
        unit(1, .2, .2, .6),  # distinct, still rank 1: over quota
        unit(0, 1, 0, 0),     # looks like class 1: rank 2 > top-1
    ])
    rows = [{"id": str(i), "imagenet_idx": 0} for i in range(5)]
    d = select(rows, emb, text, {0: 0}, top_k=1, threshold=0.95, quota=2)
    assert [d[str(i)][0] for i in range(5)] == [True, False, True, False, False]
    assert d["1"][1] == "near-duplicate"
    assert d["3"][1].startswith("surplus")
    assert d["4"][1].startswith("rank 2")
