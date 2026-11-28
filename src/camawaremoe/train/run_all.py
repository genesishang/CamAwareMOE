"""Run every experiment in one go: check the data, train and score each experiment one after
another, then write the report.

    python -m camawaremoe.train.run_all                 # check, run everything, report
    python -m camawaremoe.train.run_all --check         # only check that the data is there
    python -m camawaremoe.train.run_all --dry-run       # show the plan, run nothing
    python -m camawaremoe.train.run_all --experiments r50_asis r50_ft_i2i
    python -m camawaremoe.train.run_all --skip-missing  # run only experiments whose data is all there

The data check opens every dataset an experiment needs (train and val for its training data, test
for each test set) and stops before training anything if one is missing, saying how to get it.
Experiments run in ORDER (the as-is baselines first, they take minutes), each with all its seeds,
through the same loop as `python -m camawaremoe.train`: a stopped batch resumes where it left off
and finished runs are skipped. Then results/summary.csv is rewritten (camawaremoe.eval.report).
Everything is also logged to <data root>/runs/run_all.log. On the remote, run it in tmux:
scripts/remote_experiments.sh (the remote UI's Experiments menu does this).
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime

from ..data.datasets import get_dataset
from ..eval.report import DEFAULT_OUT, write_report
from ..utils.config import load_experiment
from ..utils.paths import REPO_ROOT, resolve_data_path

EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"
# Run order, grouped by the question each answers (EXPERIMENT_CHOICES.md, section 7). Experiments
# not listed run after these: as-is ones first, then alphabetically.
ORDER = [
    "r50_asis", "r152_asis", "mobilenet_asis",                                  # A: no training
    "r50_ft_i2i", "mobilenet_ft_i2i",                                           # B: synthetic data
    "r50_ft_i2i_camsim", "r50_ft_i2i_corrupt", "r50_ft_i2i_degraded",           # C: which damage
    "r50_ft_es", "r50_ft_i2i_es", "r50_ft_i2i_camsim_es",                       # D: real vs simulated
]


def load_all(names=None):
    """{name: experiment cfg}, in run order. names: only these (unknown names are an error)."""
    available = {p.stem: p for p in sorted(EXPERIMENTS_DIR.glob("*.yaml"))}
    if names:
        unknown = [n for n in names if n not in available]
        if unknown:
            raise SystemExit(f"Unknown experiment(s): {', '.join(unknown)}. Available: {', '.join(available)}")
        available = {n: available[n] for n in names}
    cfgs = {name: load_experiment(path) for name, path in available.items()}
    rank = {name: i for i, name in enumerate(ORDER)}
    return dict(sorted(cfgs.items(), key=lambda kv: (rank.get(kv[0], len(ORDER)), kv[1]["train"]["epochs"] > 0, kv[0])))


def needs(cfg):
    """(data cfg, split) pairs an experiment can't run without."""
    pairs = []
    if cfg["train"]["epochs"] > 0:
        pairs += [(cfg["data"], "train"), (cfg["data"], "val")]
    pairs += [(d, "test") for d in cfg["eval"]]
    return pairs


def check_data(cfgs, log=print):
    """{experiment: [missing dataset names]} (empty list = ready). Each dataset split is opened
    once; every missing dataset is explained once, below the table."""
    seen, why = {}, {}

    def missing(data_cfg, split):
        key = (data_cfg["name"], split)
        if key not in seen:
            try:
                n = len(get_dataset(data_cfg, split, transform=None))
                problem = None if n or split == "val" else f"no {split} images"
            except (FileNotFoundError, ValueError) as e:
                problem = str(e)
            seen[key] = data_cfg["name"] if problem else None
            if problem:
                why.setdefault(data_cfg["name"], problem)
        return seen[key]

    report = {name: list(dict.fromkeys(m for m in (missing(d, s) for d, s in needs(cfg)) if m))
              for name, cfg in cfgs.items()}
    width = max(len(n) for n in report) if report else 10
    for name, gaps in report.items():
        cfg = cfgs[name]
        state = "ready  " if not gaps else "MISSING"
        detail = f"  needs: {', '.join(gaps)}" if gaps else ""
        log(f"  {state}  {name:{width}s}  {cfg['train']['name']:18s} {len(cfg['seeds'])} seed(s){detail}")
    if why:
        log("\nMissing data:")
        for data_name, problem in why.items():
            log(f"  {data_name}: {problem}")
    return report


def vizwiz_top1(runs_root, name, seeds):
    """Mean VizWiz-Classification top-1 over an experiment's finished seeds, or None."""
    vals = []
    for seed in seeds:
        path = runs_root / name / f"seed{seed}" / "metrics" / "vizwiz_cls.json"
        if path.exists():
            vals.append(json.loads(path.read_text())["top1"])
    return statistics.mean(vals) if vals else None


def make_log(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(text=""):
        print(text, flush=True)
        f.write(f"{text}\n")
        f.flush()
    return log


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", help="only these (names in configs/experiments/)")
    p.add_argument("--check", action="store_true", help="only check that the data is there")
    p.add_argument("--dry-run", action="store_true", help="check the data and show the plan; run nothing")
    p.add_argument("--skip-missing", action="store_true", help="run only the experiments whose data is all there")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--runs", default="runs", help="runs folder (default: <data root>/runs)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="report CSV (default: results/summary.csv)")
    p.add_argument("--limit-batches", type=int, help="train only N batches per epoch (quick check)")
    args = p.parse_args(argv)

    runs_root = resolve_data_path(args.runs)
    log = make_log(runs_root / "run_all.log")
    log(f"\n=== run_all {datetime.now().isoformat(timespec='seconds')} ===")
    cfgs = load_all(args.experiments)
    log(f"Checking the data for {len(cfgs)} experiment(s):")
    problems = check_data(cfgs, log)
    missing = [n for n, ps in problems.items() if ps]
    if args.check:
        log(f"\n{len(cfgs) - len(missing)} ready, {len(missing)} missing data.")
        return 1 if missing else 0
    if missing and not args.skip_missing:
        log(f"\n{len(missing)} experiment(s) are missing data (above). Get it first, or pass --skip-missing "
            "to run only the ready ones.")
        return 1
    todo = [n for n in cfgs if n not in missing]
    runs = sum(len(cfgs[n]["seeds"]) for n in todo)
    log(f"\nPlan: {len(todo)} experiment(s), {runs} run(s), in this order: {', '.join(todo)}")
    if missing:
        log(f"Skipped (missing data): {', '.join(missing)}")
    if args.dry_run:
        return 0

    from ..utils.device import pick_device
    from .loop import run

    device = pick_device(args.device)
    log(f"Device: {device}")
    incomplete = []
    for i, name in enumerate(todo, 1):
        cfg = cfgs[name]
        log(f"\n--- [{i}/{len(todo)}] {name}: {cfg['model']['name']}, train: {cfg['train']['name']}, "
            f"seeds {cfg['seeds']} ---")
        start = time.time()
        for seed in cfg["seeds"]:
            run_dir = runs_root / name / f"seed{seed}"
            log(f"== seed {seed}: {run_dir}")
            run(cfg, seed, run_dir, device, args.limit_batches, log)
            if not (run_dir / "done").exists():
                incomplete.append(f"{name} seed {seed}")
        top1 = vizwiz_top1(runs_root, name, cfg["seeds"])
        log(f"{name} finished in {(time.time() - start) / 60:.1f} min"
            + (f", VizWiz top-1 {top1:.1%}" if top1 is not None else ""))

    log("\n=== Report ===")
    write_report(runs_root, args.out, log)
    if incomplete:
        log(f"\nNot finished (re-run to resume): {', '.join(incomplete)}")
        return 1
    log("\nAll experiments finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
