#!/bin/bash
# Full generation run, meant to be started inside tmux (the remote terminal UI does this).
# Prepares img2img sources (if the config uses them), builds the manifest (refuses if it would
# change an existing one), then generates.
# Re-running resumes. The tmux window stays open afterwards so the outcome can be read.
# Usage: scripts/remote_full_run.sh [CONFIG]     (default configs/generate/schnell.yaml)
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
CONFIG="${1:-configs/generate/schnell.yaml}"

# sources: prepares img2img source photos (does nothing for text-to-image configs)
uv run python -m camawaremoe.generation.sources --config "$CONFIG" &&
  uv run python -m camawaremoe.generation.manifest --config "$CONFIG" --show 0 &&
  uv run python -m camawaremoe.generation.generate --config "$CONFIG"
status=$?

echo
if [ $status -eq 0 ]; then
  echo "Run finished. Next: uv run python -m camawaremoe.generation.filter --config $CONFIG"
else
  echo "Run ended with exit code $status. Re-run this script (or Full run in the UI) to resume."
fi
echo "This tmux window stays open. Type exit to close it."
exec bash
