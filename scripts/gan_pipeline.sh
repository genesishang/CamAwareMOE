#!/bin/bash
# Every GAN step for one config, in order: index -> (check_pairs) -> train -> (evaluate) -> generate -> realism.
# check_pairs and evaluate run for gan_es only. On the 5090, start it inside tmux; on Turing,
# scripts/slurm_gan.sh submits it. Stops at the first failing step. A finished model isn't retrained
# (train refuses to overwrite last.pt) and generate skips images already on disk, so re-running after a
# failure picks up at the step that failed.
# Usage: scripts/gan_pipeline.sh [CONFIG]     (default configs/generate/gan_es.yaml)
#        PY="python" scripts/gan_pipeline.sh ...   to use an activated venv instead of uv run
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
CONFIG="${1:-configs/generate/gan_es.yaml}"
PY="${PY:-uv run python}"
MODE=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['mode'])" "$CONFIG")

step() { echo; echo "== $1 =="; $PY -m "generation.gan.$1" --config "$CONFIG" "${@:2}"; }

step index
[ "$MODE" = gan_es ] && step check_pairs
if [ -f "$($PY -c "import sys; from generation.gan.common import checkpoint, load_gan_config; print(checkpoint(load_gan_config(sys.argv[1])))" "$CONFIG")" ]; then
  echo; echo "== train: a checkpoint exists, skipping (train --force to retrain) =="
else
  step train
fi
[ "$MODE" = gan_es ] && step evaluate
step generate
step realism
echo; echo "GAN pipeline finished for $CONFIG."
