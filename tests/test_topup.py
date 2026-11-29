"""generation.topup on a fake filtered run, with FLUX and CLIP replaced by fakes."""

import csv
import json
import math

import numpy as np
import pytest
from PIL import Image

from camawaremoe.classes import class_dir_name, load_classes
from camawaremoe.utils.io import read_jsonl, write_jsonl
from generation import topup as T
from generation.common import run_dir

CLASSES = load_classes()[:3]
# kept, pass_rate per class: A short by 2, B already at the target, C short by 3
COUNTS = {CLASSES[0]["name"]: (2, 0.5), CLASSES[1]["name"]: (4, 0.9), CLASSES[2]["name"]: (1, 0.25)}
TARGET = 4
POS = {c["imagenet_idx"]: i for i, c in enumerate(load_classes())}
DIRS = 2000   # one embedding direction per image id
SLOTS = {}


@pytest.fixture
def run(gen_cfg):
    """A filtered run: counts.csv, metadata.jsonl and the kept images."""
    out = run_dir(gen_cfg, pilot=False)
    meta = []
    for c in CLASSES:
        kept, _ = COUNTS[c["name"]]
        for k in range(kept):
            rel = f"images/{class_dir_name(c)}/{c['imagenet_idx']:03d}_{k:04d}.jpg"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(out / rel)
            meta.append({"id": f"{c['imagenet_idx']:03d}_{k:04d}", "class": c["name"],
                         "imagenet_idx": c["imagenet_idx"], "image_path": rel, "file": rel, "kept": True})
    write_jsonl(out / "metadata.jsonl", meta)
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "generated", "kept", "rejected_low_rank", "rejected_duplicate", "pass_rate"])
        for name, (kept, rate) in COUNTS.items():
            w.writerow([name, 10, kept, 10 - kept, 0, rate])
    return out


def fake_generate(cfg, todo, staging, calls=None, fail_after=None):
    for i, r in enumerate(todo):
        if fail_after is not None and i == fail_after:
            raise KeyboardInterrupt
        path = staging / r["image_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(path)
        if calls is not None:
            calls.append(r["id"])


def bad(row_id):
    """Every odd-numbered top-up image fails CLIP (the object isn't there)."""
    return "_t" in row_id and int(row_id.rsplit("_", 1)[1]) % 2 == 1


def fake_score(cfg, out, rows_with_paths, duplicate_of=None):
    """Distinct embeddings: the true class in the first 200 dims, an id-based direction after.
    Bad images point at 10 other classes, so their true class ranks 11th."""
    emb = []
    for r, _ in rows_with_paths:
        v = np.zeros(200 + DIRS, np.float32)
        if bad(r["id"]):
            v[[(POS[r["imagenet_idx"]] + 1 + j) % 200 for j in range(10)]] = 1
        else:
            v[POS[r["imagenet_idx"]]] = 1
        source = duplicate_of.get(r["id"], r["id"]) if duplicate_of else r["id"]
        v[200 + SLOTS.setdefault(source, len(SLOTS))] += 1   # its own direction: never a chance duplicate
        emb.append(v / np.linalg.norm(v))
    text = np.concatenate([np.eye(200, dtype=np.float32), np.zeros((200, DIRS), np.float32)], axis=1)
    return np.stack(emb), text


def kept_per_class(out):
    n = {}
    for m in read_jsonl(out / "metadata.jsonl"):
        if m["kept"]:
            n[m["class"]] = n.get(m["class"], 0) + 1
    return n


def test_plan_asks_each_short_class_for_enough_images(gen_cfg, run):
    rows, needed = T.plan(gen_cfg, T.read_counts(run), TARGET, round_no=1)
    a, b, c = (x["name"] for x in CLASSES)
    assert needed == {a: 2, c: 3}   # b is already at the target
    per = {n: sum(r["class"] == n for r in rows) for n in (a, b, c)}
    assert per == {a: math.ceil(2 / 0.5 * 1.15), b: 0, c: math.ceil(3 / 0.25 * 1.15)}
    assert all("_t1_" in r["id"] and r["topup"] == 1 for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["seed"] for r in rows}) == len(rows)


def test_topup_fills_classes_to_the_target_and_cleans_up(gen_cfg, run):
    added = T.topup(gen_cfg, TARGET, generate=fake_generate, score=fake_score, log=lambda s: None)
    assert kept_per_class(run) == {c["name"]: TARGET for c in CLASSES}
    assert len(added) == 5
    for a in added:
        assert (run / a["file"]).exists() and a["topup"] == 1 and not bad(a["id"])
    assert not (run / T.STAGING).exists()   # staging gone, with every image that didn't make it
    on_disk = {p.stem for p in (run / "images").rglob("*.jpg")}
    assert {a["id"] for a in added} <= on_disk and not any(bad(i) for i in on_disk)
    assert {m["id"] for m in read_jsonl(run / "manifest_topup.jsonl")} == {a["id"] for a in added}
    counts = T.read_counts(run)
    assert {n: k for n, (k, _) in counts.items()} == {c["name"]: TARGET for c in CLASSES}
    [entry] = read_jsonl(run / "topup_log.jsonl")
    assert entry["round"] == 1 and entry["target"] == TARGET and entry["added"] == 5


def test_a_near_duplicate_of_a_kept_image_is_not_added(gen_cfg, run):
    a = CLASSES[0]
    first = f"{a['imagenet_idx']:03d}_t1_0000"   # make it look exactly like an existing kept image
    duplicate = {first: f"{a['imagenet_idx']:03d}_0000"}
    T.topup(gen_cfg, TARGET, generate=fake_generate, log=lambda s: None,
            score=lambda cfg, out, rows: fake_score(cfg, out, rows, duplicate))
    assert first not in {m["id"] for m in read_jsonl(run / "metadata.jsonl")}
    assert kept_per_class(run)[a["name"]] == TARGET   # filled with another image instead


def test_a_stopped_topup_resumes_without_regenerating(gen_cfg, run):
    calls = []
    with pytest.raises(KeyboardInterrupt):
        T.topup(gen_cfg, TARGET, log=lambda s: None, score=fake_score,
                generate=lambda cfg, todo, staging: fake_generate(cfg, todo, staging, calls, fail_after=5))
    assert (run / T.STAGING / "plan.json").exists() and len(calls) == 5
    first = list(calls)
    T.topup(gen_cfg, 999, log=lambda s: None, score=fake_score,   # the saved plan wins over a new target
            generate=lambda cfg, todo, staging: fake_generate(cfg, todo, staging, calls))
    assert not set(first) & set(calls[5:])   # nothing generated twice
    assert kept_per_class(run) == {c["name"]: TARGET for c in CLASSES}


def test_dry_run_changes_nothing(gen_cfg, run):
    before = (run / "metadata.jsonl").read_text()
    T.topup(gen_cfg, TARGET, dry_run=True, generate=fake_generate, score=fake_score, log=lambda s: None)
    assert not (run / T.STAGING).exists() and (run / "metadata.jsonl").read_text() == before


def test_a_second_round_gets_new_ids(gen_cfg, run):
    T.topup(gen_cfg, TARGET, generate=fake_generate, score=fake_score, log=lambda s: None)
    T.topup(gen_cfg, TARGET + 1, generate=fake_generate, score=fake_score, log=lambda s: None)
    rounds = [e["round"] for e in read_jsonl(run / "topup_log.jsonl")]
    assert rounds == [1, 2]
    assert any("_t2_" in m["id"] for m in read_jsonl(run / "metadata.jsonl"))
    assert kept_per_class(run) == {c["name"]: TARGET + 1 for c in CLASSES}


def test_nothing_to_do_when_every_class_is_at_the_target(gen_cfg, run):
    lines = []
    assert T.topup(gen_cfg, 1, generate=fake_generate, score=fake_score, log=lines.append) == []
    assert "Nothing to do" in lines[-1]


def test_training_sees_the_added_images(gen_cfg, run, monkeypatch):
    from camawaremoe.data.datasets import get_dataset

    monkeypatch.setenv("CAMAWAREMOE_DATA_ROOT", str(run.parent.parent))
    T.topup(gen_cfg, TARGET, generate=fake_generate, score=fake_score, log=lambda s: None)
    data = {"name": "x", "kind": "synthetic", "runs": [str(run.relative_to(run.parent.parent))]}
    seen = sum(len(get_dataset(data, s, transform=None)) for s in ("train", "val", "test"))
    assert seen == TARGET * len(CLASSES)
    json.dumps(read_jsonl(run / "metadata.jsonl"))   # still plain JSON lines
