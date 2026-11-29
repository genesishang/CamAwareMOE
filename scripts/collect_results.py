"""Gather the baseline results into one table.

    python scripts/collect_results.py

Reads results/<run>/es_summary.json (from eval_es.py) and
results/<run>/history.json + config.json (from train_baseline.py), and writes:
    results/baseline_results.csv
    results/baseline_results.md
Runs that are missing or not finished yet get blank cells.
If a run also has es_summary_down<N>.json (eval_es.py --downsample N),
extra "(Npx)" ES columns are added.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

# (row label, folder under results/)
RUNS = [
    ("Pretrained only", "pretrained_only"),
    ("Clean", "mobilenet_v3_clean"),
    ("Mixed", "mobilenet_v3_mixed"),
    ("Flaws", "mobilenet_v3_flaws"),
    ("Camera", "mobilenet_v3_camera"),
]

# (column title, where the number comes from)
COLUMNS = [
    "Model", "Params", "Epochs",
    "Held-out clean %", "Held-out damaged %",
    "ES auto-exposure %", "ES test manual %", "ES val manual %",
]
ES_FOLDERS = {
    "ES auto-exposure %": "es-test/auto_exposure",
    "ES test manual %": "es-test/param_control",
    "ES val manual %": "es-val/param_control",
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def count_params(folder):
    """Build the model without weights (no download) and count its numbers."""
    try:
        from torchvision import models as tv_models

        from models import build_model, count_parameters
    except ImportError:
        return None
    if folder == "pretrained_only":
        # eval_es.py uses the full ImageNet-1K MobileNet and keeps 200 of its outputs.
        return count_parameters(tv_models.mobilenet_v3_large(weights=None))
    config = read_json(RESULTS / folder / "config.json")
    if config is None:
        return None
    return count_parameters(build_model(config.get("model", "mobilenet_v3"), pretrained=False))


def downsample_suffixes():
    """Suffixes like "_down64" for which any run has es_summary_down64.json."""
    found = {f.stem[len("es_summary"):] for f in RESULTS.glob("*/es_summary_down*.json")}
    return sorted(found, key=lambda x: int(x[len("_down"):]) if x[len("_down"):].isdigit() else 0)


def down_columns(suffix):
    n = suffix[len("_down"):]
    return {f"{col[:-2]} ({n}px) %": (key, suffix) for col, key in ES_FOLDERS.items()}


def collect(columns, suffixes):
    rows = []
    for label, folder in RUNS:
        row = {c: "" for c in columns}
        row["Model"] = label
        if not (RESULTS / folder).exists():
            rows.append(row)
            continue

        params = count_params(folder)
        if params is not None:
            row["Params"] = f"{params / 1e6:.2f}M"

        history = read_json(RESULTS / folder / "history.json")
        if history:
            last = history[-1]
            config = read_json(RESULTS / folder / "config.json") or {}
            total = config.get("epochs")
            row["Epochs"] = f"{last['epoch']}/{total}" if total else str(last["epoch"])
            row["Held-out clean %"] = f"{last['holdout_clean']:.1f}"
            row["Held-out damaged %"] = f"{last['holdout_damaged']:.1f}"
        elif folder == "pretrained_only":
            row["Epochs"] = "0"

        summary = read_json(RESULTS / folder / "es_summary.json") or {}
        for col, key in ES_FOLDERS.items():
            if key in summary:
                row[col] = f"{summary[key]['overall']:.1f}"
        for suffix in suffixes:
            down = read_json(RESULTS / folder / f"es_summary{suffix}.json") or {}
            for col, (key, _) in down_columns(suffix).items():
                if key in down:
                    row[col] = f"{down[key]['overall']:.1f}"
        rows.append(row)
    return rows


def write(rows, columns, suffixes):
    with open(RESULTS / "baseline_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# MobileNetV3 baselines",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r[c] for c in columns) + " |")
    lines += [
        "",
        "ES columns use the 100-photo ImageNet-ES sample (100 photos per folder), "
        "not the full dataset, so each photo is worth 1 point.",
        "Held-out columns are from the last finished epoch on held-out Tiny-ImageNet images "
        "(damaged = same images with a fixed random flaw or camera setting).",
        "Blank cells: that run or evaluation has not finished yet.",
    ]
    for suffix in suffixes:
        n = suffix[len("_down"):]
        lines.append(f"({n}px) columns: each test photo was first shrunk to {n}x{n} "
                     f"(eval_es.py --downsample {n}) to match the 64x64 Tiny-ImageNet training images.")
    lines.append("")
    (RESULTS / "baseline_results.md").write_text("\n".join(lines))


def main():
    suffixes = downsample_suffixes()
    columns = COLUMNS + [c for s in suffixes for c in down_columns(s)]
    rows = collect(columns, suffixes)
    write(rows, columns, suffixes)
    print((RESULTS / "baseline_results.md").read_text())
    print(f"Saved {RESULTS / 'baseline_results.csv'} and {RESULTS / 'baseline_results.md'}")


if __name__ == "__main__":
    main()
