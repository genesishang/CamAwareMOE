#!/bin/bash
# Run every experiment (configs/experiments/), meant to be started inside tmux (the remote terminal
# UI's Experiments menu does this): checks the data first and stops if any is missing, trains and
# scores each experiment in turn, then writes results/summary.csv. Re-running resumes: finished runs
# are skipped and a stopped one continues from its last epoch. The tmux window stays open afterwards.
# Usage: scripts/remote_experiments.sh [run_all options, e.g. --skip-missing or --experiments r50_asis]
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

uv run python -m camawaremoe.train.run_all "$@"
status=$?

echo
if [ $status -eq 0 ]; then
  echo "All experiments finished. The report is in results/summary.csv (Experiments → Report only copies it to your Mac)."
else
  echo "Ended with exit code $status (see above, or <data root>/runs/run_all.log). Re-run to resume."
fi
echo "This tmux window stays open. Type exit to close it."
exec bash
