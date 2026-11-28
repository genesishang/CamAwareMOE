"""Train and/or evaluate an experiment (configs/experiments/*.yaml), one run per seed.

    python -m camawaremoe.train --config configs/experiments/r50_asis.yaml
    python -m camawaremoe.train --config configs/experiments/r50_ft_i2i.yaml --seeds 0

Runs go to <data root>/runs/<experiment>/seed<k>/ (runs_quick/ with --limit-batches). Running the
same command again resumes a stopped run and skips finished ones; a run folder made with different
settings is refused (use a new experiment name, or --force). Then compare: python -m camawaremoe.eval.report
"""

import argparse
import shutil

from ..utils.config import load_experiment
from ..utils.device import pick_device
from ..utils.paths import resolve_data_path
from .loop import run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="experiment YAML (configs/experiments/...)")
    p.add_argument("--seeds", type=int, nargs="+", help="run only these seeds (default: the experiment's)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--runs", help="runs folder (default: <data root>/runs; runs_quick with --limit-batches)")
    p.add_argument("--force", action="store_true", help="delete existing runs of these seeds and start over")
    p.add_argument("--limit-batches", type=int, help="train only N batches per epoch (quick check)")
    args = p.parse_args()

    cfg = load_experiment(args.config)
    # Quick checks never land in runs/, so they can't pass for finished results.
    runs = args.runs or ("runs_quick" if args.limit_batches is not None else "runs")
    device = pick_device(args.device)
    print(f"{cfg['experiment']}: {cfg['model']['name']}, train: {cfg['train']['name']}, on {device}")
    for seed in args.seeds or cfg["seeds"]:
        run_dir = resolve_data_path(runs) / cfg["experiment"] / f"seed{seed}"
        if args.force and run_dir.exists():
            shutil.rmtree(run_dir)
        print(f"\n== seed {seed}: {run_dir}")
        run(cfg, seed, run_dir, device, args.limit_batches)
    print("\nCompare runs: python -m camawaremoe.eval.report")


if __name__ == "__main__":
    main()
