"""Gather every run into one table: one row per model, mean ± std over seeds.

    python -m baselines.collect
    python -m baselines.collect --out results/mobilenet_baselines     # refresh the copy in git

Reads, for every run folder in <data root>/runs/baselines/:
    config.json        how the run was trained (baselines.train)
    summary.json       best epoch and the full ES-tune check (baselines.train)
    history.json       Tiny held-out accuracy per epoch (baselines.train)
    test_summary.json  ES-test auto and VizWiz accuracy (baselines.test)
    test_summary_manual.json  ES-test manual accuracy (baselines.test --tag manual)
and writes (to --out, default the same folder):
    baseline_runs.csv      one line per run (seed)
    baseline_results.csv   one line per model (seeds averaged)
    baseline_results.md    the table
Runs with extra training sets get rows of their own. Runs that are not finished yet get blank
cells. Folders named smoke_* (and folders that aren't runs) are skipped.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from .common import runs_dir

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


def extra_label(config):
    """'' for runs without extra training sets, else e.g. 'gan_es_v2_pc150_p0 (30,000)'."""
    used = (config or {}).get("extra_used") or {}
    if not used:
        return ""
    names = ", ".join(Path(c.rstrip("/")).stem for c in used)
    return f"{names} ({sum(used.values()):,})" + (" geometric" if config.get("extra_mode") == "geometric" else "")


def run_record(folder, results):
    """Everything we know about one run folder, or None if it is not a run."""
    config = read_json(folder / "config.json")
    tests = read_json(folder / "test_summary.json") or {}
    tests.update(read_json(folder / "test_summary_manual.json") or {})
    if folder.name == "pretrained_only":
        rec = {"train_data": "none (pretrained only)", "mode": "-", "extra": "", "seed": None}
    elif config is None or "train_data" not in config:
        return None
    else:
        rec = {"train_data": config["train_data"], "mode": config.get("mode", "?"), "extra": extra_label(config),
               "seed": config.get("seed", 0)}
    rec["run"] = str(folder.relative_to(results))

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


def collect(results):
    folders = [f for f in sorted(results.iterdir()) if f.is_dir()] if results.exists() else []
    runs = [r for f in folders if not f.name.startswith("smoke")
            for r in [run_record(f, results)] if r is not None]

    groups = {}
    for r in runs:
        groups.setdefault((r["train_data"], r["mode"], r["extra"]), []).append(r)

    def order(key):
        data, mode, extra = key
        d = 0 if data.startswith("none") else 1 if data == "tiny+es" else 2
        return d, extra, MODE_ORDER.index(mode) if mode in MODE_ORDER else 9

    table = []
    for key in sorted(groups, key=order):
        rs = groups[key]
        seeds = sorted(r["seed"] for r in rs if r["seed"] is not None)
        row = {"Training data": key[0], "Mode": key[1], "Extra": key[2] or "-",
               "Seeds": ",".join(map(str, seeds)) if seeds else "-"}
        for col, k in METRICS:
            row[col] = mean_std([r.get(k) for r in rs])
        table.append(row)
    return runs, table


def write(runs, table, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = ["Training data", "Mode", "Extra", "Seeds"] + [c for c, _ in METRICS]
    with open(out / "baseline_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    run_cols = ["run", "train_data", "mode", "extra", "seed", "epochs_done"] + [k for _, k in METRICS]
    with open(out / "baseline_runs.csv", "w", newline="") as f:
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
             "|" + "|".join(["---"] * 4 + ["---:"] * (len(cols) - 4)) + "|"]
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
        "Blank cells: not finished yet.",
        "",
    ]
    (out / "baseline_results.md").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", help="run folders (default: <data root>/runs/baselines)")
    p.add_argument("--out", help="where the tables go (default: the --runs folder)")
    args = p.parse_args(argv)
    results = runs_dir(args.runs)
    out = Path(args.out) if args.out else results
    runs, table = collect(results)
    if not runs:
        raise SystemExit(f"No runs in {results}: train with python -m baselines.train first.")
    write(runs, table, out)
    print((out / "baseline_results.md").read_text())
    print(f"Saved {out / 'baseline_results.md'}, baseline_results.csv and baseline_runs.csv")


if __name__ == "__main__":
    main()
