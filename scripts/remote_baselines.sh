#!/bin/bash
# The baselines plan (scripts/baselines_plan.sh) inside tmux: the remote UI's Experiments → Tiny ImageNet baselines → Run the plan starts it in
# session 'baselines'. Its output also goes to <data root>/runs/baselines/logs/plan.log, which Experiments → Tiny ImageNet baselines → Results
# reads for failed steps. Above it, a pane shows the progress board (bars per run, ETA; python -m baselines.progress
# --watch). The tmux window stays open afterwards so the outcome can be read.
# Usage: [STEPS=train,manual] [JOBS=N] [WORKERS=N] [ONLY=...] scripts/remote_baselines.sh      (see scripts/baselines_plan.sh)
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
LOGS=$(uv run --quiet python -c 'from baselines.common import runs_dir; print(runs_dir() / "logs")') || exit 1
mkdir -p "$LOGS"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] plan started (STEPS=${STEPS:-train,manual}, JOBS=${JOBS:-4}, WORKERS=${WORKERS:-auto})" >> "$LOGS/plan.log"
# The progress board (python -m baselines.progress --watch) in a pane above the plan's output, when inside tmux.
if [ -n "${TMUX:-}" ]; then
  BOARD="uv run --quiet python -m baselines.progress --watch --every 20"
  tmux split-window -d -b -v -l 70% -c "$PWD" "$BOARD" 2>/dev/null \
    || tmux split-window -d -b -v -p 70 -c "$PWD" "$BOARD" 2>/dev/null \
    || echo "(Couldn't open the progress pane: run uv run python -m baselines.progress --watch in another window.)"
fi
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
