import json

import pytest

from camawaremoe.data.datasets import Item
from camawaremoe.eval.evaluate import score
from camawaremoe.eval.report import summarize


def test_any_label_counts_and_breakdowns():
    items = [Item("a", [3], {"flaws": ["BLR"], "iso": 250}),
             Item("b", [3], {"flaws": ["BLR", "DRK"], "iso": 250}),
             Item("c", [2, 7], {"flaws": [], "iso": 16000}),
             Item("d", [9], {"flaws": ["NON"], "iso": None})]
    top5 = [[3, 1, 2, 4, 5],     # right
            [1, 3, 2, 4, 5],     # right at top-5 only
            [7, 8, 9, 10, 11],   # its second label is right
            [0, 1, 2, 4, 5]]     # wrong
    m = score(items, top5, ["flaws", "iso"], names=[f"c{i}" for i in range(12)])
    assert (m["n"], m["top1"], m["top5"]) == (4, 0.5, 0.75)
    b = m["breakdowns"]
    assert b["flaws=BLR"] == {"n": 2, "top1": 0.5, "top5": 1.0}
    assert b["flaws=DRK"]["n"] == 1 and b["flaws=NON"]["top1"] == 0.0
    assert b["iso=250"]["n"] == 2 and b["iso=16000"]["top1"] == 1.0 and "iso=None" not in b
    assert m["per_class"]["c3"] == {"n": 2, "top1": 0.5, "top5": 1.0}


def test_empty_dataset_scores_none():
    assert score([], [])["top1"] is None


def test_report_averages_seeds(tmp_path):
    for seed, top1 in ((0, 0.4), (1, 0.6)):
        path = tmp_path / f"r50_asis/seed{seed}/metrics/vizwiz_cls.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"experiment": "r50_asis", "model": "resnet50", "train_data": None,
                                    "dataset": "vizwiz_cls", "seed": seed, "n": 10, "top1": top1, "top5": 0.9}))
    [row] = summarize(tmp_path)
    assert row["seeds"] == 2 and row["top1"] == pytest.approx(0.5) and row["top1_std"] == pytest.approx(0.1414)


def metric(root, experiment, seed, dataset, n=10, top1=0.5):
    path = root / f"{experiment}/seed{seed}/metrics/{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"experiment": experiment, "model": "resnet50", "train_data": None, "dataset": dataset,
                                "seed": seed, "n": n, "top1": top1, "top5": 0.9}))


def test_report_counts_seeds_per_dataset_and_leaves_out_empty_ones(tmp_path):
    metric(tmp_path, "exp", 0, "a", top1=0.4)
    metric(tmp_path, "exp", 1, "a", top1=0.6)
    metric(tmp_path, "exp", 0, "b")                       # one seed so far
    metric(tmp_path, "exp", 0, "es_val_train", n=0, top1=None)   # no test slice
    rows = {r["dataset"]: r for r in summarize(tmp_path)}
    assert set(rows) == {"a", "b"}
    assert rows["a"]["seeds"] == 2 and rows["b"]["seeds"] == 1 and rows["b"]["top1_std"] is None


def test_write_report_with_no_results_writes_nothing(tmp_path):
    from camawaremoe.eval.report import write_report

    out = tmp_path / "summary.csv"
    assert write_report(tmp_path, out, log=lambda s: None) == [] and not out.exists()
    metric(tmp_path, "exp", 0, "a")
    assert len(write_report(tmp_path, out, log=lambda s: None)) == 1 and out.exists()

