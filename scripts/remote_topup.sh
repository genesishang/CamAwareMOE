#!/bin/bash
# Top up a filtered run to a target number of images per class (generation.topup), meant to be
# started inside tmux (the remote UI's Filter → Top up does this). Re-running resumes a stopped
# top-up. The tmux window stays open afterwards so the outcome can be read.
# Usage: scripts/remote_topup.sh CONFIG TARGET [more generation.topup options, e.g. --strengths 0.65 0.8]
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
CONFIG="$1"; TARGET="$2"; shift 2

uv run python -m generation.topup --config "$CONFIG" --target "$TARGET" "$@"
status=$?

echo
if [ $status -eq 0 ]; then
  echo "Top-up finished. counts.csv in the run folder has the new numbers."
else
  echo "Top-up ended with exit code $status. Re-run it (Filter → Top up) to resume."
fi
echo "This tmux window stays open. Type exit to close it."
exec bash
