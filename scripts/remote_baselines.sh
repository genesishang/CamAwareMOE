#!/bin/bash
# The baselines plan (scripts/baselines_plan.sh) inside tmux: the remote UI's Experiments → Tiny ImageNet baselines → Run the plan starts it in
# session 'baselines'. Its output also goes to <data root>/runs/baselines/logs/plan.log, which Experiments → Tiny ImageNet baselines → Results
# reads for failed steps. The tmux window stays open afterwards so the outcome can be read.
# Usage: [STEPS=train,manual] [JOBS=N] [ONLY=...] scripts/remote_baselines.sh      (see scripts/baselines_plan.sh)
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
LOGS=$(uv run --quiet python -c 'from baselines.common import runs_dir; print(runs_dir() / "logs")') || exit 1
mkdir -p "$LOGS"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] plan started (STEPS=${STEPS:-train,manual}, JOBS=${JOBS:-1})" >> "$LOGS/plan.log"
bash scripts/baselines_plan.sh 2>&1 | tee -a "$LOGS/plan.log"
status=${PIPESTATUS[0]}

echo
if [ "$status" -eq 0 ]; then
  echo "Baselines plan finished. Experiments → Tiny ImageNet baselines → Results (in the remote UI) copies the table to your Mac."
else
  echo "The plan ended with failed steps or exit code $status (above; each step's log is in $LOGS)."
  echo "Run the plan again to retry: finished steps are skipped."
fi
echo "This tmux window stays open. Type exit to close it."
exec bash
