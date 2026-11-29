"""Gather every run into one table: one row per model, mean ± std over seeds.

    python scripts/collect_results.py

Reads, for every folder under results/ (and results/tiny_only_sample100/):
    config.json        how the run was trained (train_baseline.py)
    summary.json       best epoch and the full ES-tune check (train_baseline.py)
    history.json       Tiny held-out accuracy per epoch (train_baseline.py)
    test_summary.json  ES-test auto and VizWiz accuracy (eval_es.py)
    test_summary_manual.json  ES-test manual accuracy (eval_es.py --tag manual)
and writes:
    results/baseline_runs.csv      one line per run (seed)
    results/baseline_results.csv   one line per model (seeds averaged)
    results/baseline_results.md    the table
Runs that are not finished yet get blank cells. Folders named smoke_* are skipped.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OLD = RESULTS / "tiny_only_sample100"

METRICS = [  # (column, key in the per-run record)
    ("Tiny held-out clean %", "holdout_clean"),
    ("Tiny held-out damaged %", "holdout_damaged"),
    ("ES-tune auto %", "es_tune_auto"),
    ("ES-test auto % (10,000)", "es_test_auto"),
    ("VizWiz % (55 classes)", "vizwiz"),
    ("ES-test manual % (54,000)", "es_test_manual"),
]
MODE_ORDER = ["clean", "mixed", "flaws", "camera"]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def run_record(folder):
    """Everything we know about one run folder, or None if it is not a run."""
    config = read_json(folder / "config.json")
    tests = read_json(folder / "test_summary.json") or {}
    tests.update(read_json(folder / "test_summary_manual.json") or {})
    if folder.name == "pretrained_only":
        rec = {"train_data": "none (pretrained only)", "mode": "-", "seed": None}
    elif config is None:
        return None
    else:
        old = folder.parent == OLD or "train_data" not in config
        rec = {"train_data": "tiny (old split)" if old else config["train_data"],
               "mode": config.get("mode", "?"), "seed": config.get("seed", 0)}
    rec["run"] = str(folder.relative_to(RESULTS))

    summary = read_json(folder / "summary.json") or {}
    history = read_json(folder / "history.json") or []
    epochs = (config or {}).get("epochs")
    row = summary.get("best_row") or (history[-1] if history else {})
    rec["epochs_done"] = f"{len(history)}/{epochs}" if epochs else ""
    rec["holdout_clean"] = row.get("holdout_clean")
    rec["holdout_damaged"] = row.get("holdout_damaged")
    full = summary.get("es_tune_full") or {}
    rec["es_tune_auto"] = full.get("auto", row.get("es_tune_auto"))
    for key in ["es_tune", "es_test_auto", "vizwiz", "es_test_manual"]:
        if key in tests:
            rec[key] = tests[key]["overall"]
            rec[f"n_{key}"] = tests[key]["n_images"]
    if rec.get("es_tune_auto") is None and "es_tune" in tests:  # eval-only rows
        by = tests["es_tune"].get("by_capture", {})
        rec["es_tune_auto"] = by.get("auto")
    return rec


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return ""
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{m:.1f}"
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return f"{m:.1f} ± {sd:.1f}"


def collect():
    folders = [f for f in sorted(RESULTS.iterdir()) if f.is_dir()]
    folders += [f for f in sorted(OLD.iterdir()) if f.is_dir()] if OLD.exists() else []
    runs = [r for f in folders if not f.name.startswith("smoke") and f != OLD
            for r in [run_record(f)] if r is not None]

    groups = {}
    for r in runs:
        groups.setdefault((r["train_data"], r["mode"]), []).append(r)

    def order(key):
        data, mode = key
        d = 0 if data.startswith("none") else 1 if data == "tiny+es" else 2
        return d, MODE_ORDER.index(mode) if mode in MODE_ORDER else 9

    table = []
    for key in sorted(groups, key=order):
        rs = groups[key]
        seeds = sorted(r["seed"] for r in rs if r["seed"] is not None)
        row = {"Training data": key[0], "Mode": key[1],
               "Seeds": ",".join(map(str, seeds)) if seeds else "-"}
        for col, k in METRICS:
            row[col] = mean_std([r.get(k) for r in rs])
        table.append(row)
    return runs, table


def write(runs, table):
    cols = ["Training data", "Mode", "Seeds"] + [c for c, _ in METRICS]
    with open(RESULTS / "baseline_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    run_cols = ["run", "train_data", "mode", "seed", "epochs_done"] + [k for _, k in METRICS]
    with open(RESULTS / "baseline_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=run_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    sizes = {}
    for r in runs:
        for k in ["es_test_auto", "vizwiz", "es_test_manual"]:
            if r.get(f"n_{k}"):
                sizes[k] = r[f"n_{k}"]
    lines = ["# MobileNetV3 baselines", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * 3 + ["---:"] * (len(cols) - 3)) + "|"]
    for row in table:
        lines.append("| " + " | ".join(row[c] for c in cols) + " |")
    lines += [
        "",
        "Test sizes: ES-test auto-exposure "
        f"{sizes.get('es_test_auto', 10000):,} photos (1,000 scenes, never trained on); "
        f"VizWiz-Classification {sizes.get('vizwiz', 2397):,} photos with at least one of the 55 classes "
        "shared with Tiny-ImageNet (prediction restricted to those 55; right if it matches any label). "
        f"ES-test manual settings {sizes.get('es_test_manual', 54000):,} photos (same 1,000 test scenes, "
        "54 camera settings each, never trained on). "
        "ES-tune: 200 validation scenes (2,000 auto photos), used to pick the best epoch. "
        "Tiny held-out: 10,000 images (50 per class), clean and with fixed damage.",
        "Values are mean ± standard deviation over seeds when there are several. "
        "Tiny held-out and ES-tune use the best epoch (best ES-tune auto). "
        "\"tiny (old split)\" = the earlier Tiny-only runs (my own 450/50 split), re-tested on the full tests. "
        "Blank cells: not finished yet.",
        "",
    ]
    (RESULTS / "baseline_results.md").write_text("\n".join(lines))


def main():
    runs, table = collect()
    write(runs, table)
    print((RESULTS / "baseline_results.md").read_text())
    print(f"Saved {RESULTS / 'baseline_results.md'}, baseline_results.csv and baseline_runs.csv")


if __name__ == "__main__":
    main()
