"""Collect every run's results into one comparison table (in git, unlike the runs themselves).

    python -m camawaremoe.eval.report

Reads <data root>/runs/<experiment>/seed<k>/metrics/<dataset>.json, averages over seeds, writes
results/summary.csv and prints it.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict

from ..utils.paths import REPO_ROOT, resolve_data_path, resolve_repo_path


def summarize(runs_root):
    """One row per (experiment, dataset): mean top-1/top-5 over seeds, and the top-1 spread."""
    by_key = defaultdict(list)
    for path in sorted(runs_root.glob("*/seed*/metrics/*.json")):
        m = json.loads(path.read_text())
        by_key[(m["experiment"], m["dataset"])].append(m)
    rows = []
    for (experiment, dataset), runs in sorted(by_key.items()):
        runs = [r for r in runs if r["n"]]  # skip empty datasets
        if not runs:
            continue
        top1 = [r["top1"] for r in runs]
        rows.append({
            "experiment": experiment, "dataset": dataset, "model": runs[0]["model"],
            "train_data": runs[0]["train_data"], "seeds": len(runs), "images": runs[0]["n"],
            "top1": round(statistics.mean(top1), 4),
            "top1_std": round(statistics.stdev(top1), 4) if len(top1) > 1 else None,
            "top5": round(statistics.mean(r["top5"] for r in runs), 4),
        })
    return rows


DEFAULT_OUT = REPO_ROOT / "results" / "summary.csv"


def write_report(runs_root, out=DEFAULT_OUT, log=print):
    """Summarize the runs, write the CSV and print the table. Returns the rows ([] if no results)."""
    rows = summarize(runs_root)
    if not rows:
        log(f"No results under {runs_root} yet.")
        return rows
    out = resolve_repo_path(out)   # a relative --out is relative to the repo, like the default
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log(f"{'experiment':24s} {'dataset':24s} {'seeds':>5s} {'top-1':>7s} {'top-5':>7s}")
    for r in rows:
        log(f"{r['experiment']:24s} {r['dataset']:24s} {r['seeds']:5d} {r['top1']:7.1%} {r['top5']:7.1%}")
    log(f"\nWrote {out}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs", help="runs folder (default: <data root>/runs)")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()
    if not write_report(resolve_data_path(args.runs), args.out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
