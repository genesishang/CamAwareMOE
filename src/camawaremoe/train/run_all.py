"""Run every experiment in one go: check the data, train and score each experiment one after
another, then write the report.

    python -m camawaremoe.train.run_all                 # check, run everything, report
    python -m camawaremoe.train.run_all --check         # only check that the data is there
    python -m camawaremoe.train.run_all --dry-run       # show the plan, run nothing
    python -m camawaremoe.train.run_all --experiments r50_asis r50_ft_i2i
    python -m camawaremoe.train.run_all --skip-missing  # run only experiments whose data is all there
    python -m camawaremoe.train.run_all --one-seed      # only the one-seed baselines (as-is: r50, r152, mobilenet)
    python -m camawaremoe.train.run_all --experiments r50_ft_i2i --force   # delete its runs, redo them
    python -m camawaremoe.train.run_all --limit-batches 2   # quick check: runs go to runs_quick/

The data check opens every dataset an experiment needs (train and val for its training data, test
for each test set) and stops before training anything if one is missing, saying how to get it.
Experiments run in ORDER (the as-is baselines first, they take minutes), each with all its seeds,
through the same loop as `python -m camawaremoe.train`: a stopped batch resumes where it left off
and finished runs are skipped. A run that fails (a bad image, out of GPU memory) is logged and the
batch goes on with the next one. Then results/summary.csv is rewritten (camawaremoe.eval.report).
Experiments whose runs are all finished skip the data check. Everything is also logged to
<runs>/run_all.log. On the remote, run it in tmux: scripts/remote_experiments.sh (the remote UI's
Experiments menu does this).

--limit-batches runs go to <data root>/runs_quick/ and write the report there, never into runs/ or
results/, so a quick check can't pass for finished results.

Exit codes: 0 everything finished, 1 a run failed or didn't finish, 3 data missing (nothing trained).
"""

import argparse
import json
import shutil
import statistics
import sys
import time
import traceback
from datetime import datetime

from ..data.datasets import get_dataset
from ..eval.report import DEFAULT_OUT, write_report
from ..utils.config import load_experiment
from ..utils.paths import REPO_ROOT, resolve_data_path, resolve_repo_path

MISSING_DATA = 3   # exit code: some experiment's data isn't there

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


def all_finished(cfg, runs_root):
    from .loop import finished

    return all(finished(cfg, runs_root / cfg["experiment"] / f"seed{s}") for s in cfg["seeds"])


class Log:
    """Print and append to a log file."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a")

    def __call__(self, text=""):
        print(text, flush=True)
        self.file.write(f"{text}\n")
        self.file.flush()

    def close(self):
        self.file.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", help="only these (names in configs/experiments/)")
    p.add_argument("--check", action="store_true", help="only check that the data is there")
    p.add_argument("--dry-run", action="store_true", help="check the data and show the plan; run nothing")
    p.add_argument("--skip-missing", action="store_true", help="run only the experiments whose data is all there")
    p.add_argument("--one-seed", action="store_true",
                   help="only the experiments with a single seed (the as-is baselines); the data check covers only them")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--runs", help="runs folder (default: <data root>/runs; runs_quick with --limit-batches)")
    p.add_argument("--out", help="report CSV (default: results/summary.csv; <runs>/summary.csv with --limit-batches)")
    p.add_argument("--limit-batches", type=int, help="train only N batches per epoch (quick check)")
    p.add_argument("--force", action="store_true", help="delete the chosen experiments' runs and start them over")
    args = p.parse_args(argv)

    quick = args.limit_batches is not None
    runs_root = resolve_data_path(args.runs or ("runs_quick" if quick else "runs"))
    out = resolve_repo_path(args.out) if args.out else (runs_root / "summary.csv" if quick else DEFAULT_OUT)
    log = Log(runs_root / "run_all.log")
    try:
        return batch(args, runs_root, out, log)
    finally:
        log.close()


def batch(args, runs_root, out, log):
    log(f"\n=== run_all {datetime.now().isoformat(timespec='seconds')} ===")
    if args.limit_batches is not None:
        log(f"Quick check ({args.limit_batches} batches per epoch): runs in {runs_root}, report to {out}")
    cfgs = load_all(args.experiments)
    if args.one_seed:
        cfgs = {n: c for n, c in cfgs.items() if len(c["seeds"]) == 1}
        if not cfgs:
            log("No one-seed experiments to run (--one-seed).")
            return 0
        log(f"One-seed experiments only: {', '.join(cfgs)}")
    if args.force and not (args.check or args.dry_run):
        for name, cfg in cfgs.items():
            for seed in cfg["seeds"]:
                shutil.rmtree(runs_root / name / f"seed{seed}", ignore_errors=True)
        log(f"--force: deleted the runs of {', '.join(cfgs)}")
    done = {n for n, c in cfgs.items() if all_finished(c, runs_root)}
    to_check = {n: c for n, c in cfgs.items() if n not in done}
    log(f"Checking the data for {len(to_check)} experiment(s)" + (f" ({len(done)} already finished)" if done else "")
        + ":")
    problems = check_data(to_check, log)
    missing = [n for n, ps in problems.items() if ps]
    if args.check:
        log(f"\n{len(cfgs) - len(missing)} ready or finished, {len(missing)} missing data.")
        return MISSING_DATA if missing else 0
    if missing and not args.skip_missing:
        log(f"\n{len(missing)} experiment(s) are missing data (above). Get it first, or pass --skip-missing "
            "to run only the ready ones.")
        return MISSING_DATA
    todo = [n for n in cfgs if n not in missing]
    runs = sum(len(cfgs[n]["seeds"]) for n in todo)
    log(f"\nPlan: {len(todo)} experiment(s), {runs} run(s), in this order: {', '.join(todo)}")
    if missing:
        log(f"Skipped (missing data): {', '.join(missing)}")
    if args.dry_run:
        return 0

    import torch

    from ..utils.device import pick_device
    from .loop import finished, run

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
            try:
                run(cfg, seed, run_dir, device, args.limit_batches, log)
            except KeyboardInterrupt:
                raise
            except Exception as e:   # one bad run mustn't end the batch; its progress is in last.pt
                log(traceback.format_exc())
                log(f"{name} seed {seed} failed: {type(e).__name__}: {e}. Going on with the next run.")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if not finished(cfg, run_dir):
                incomplete.append(f"{name} seed {seed}")
        top1 = vizwiz_top1(runs_root, name, cfg["seeds"])
        log(f"{name} finished in {(time.time() - start) / 60:.1f} min"
            + (f", VizWiz top-1 {top1:.1%}" if top1 is not None else ""))

    log("\n=== Report ===")
    write_report(runs_root, out, log)
    if incomplete:
        log(f"\nNot finished (re-run to resume): {', '.join(incomplete)}")
        return 1
    log("\nAll experiments finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
