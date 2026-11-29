#!/bin/bash
# Every GAN step for one config, in order: index -> (check_pairs) -> train -> (evaluate) -> generate -> realism.
# check_pairs and evaluate run for gan_es only. On the 5090, start it inside tmux; on Turing,
# scripts/slurm_gan.sh submits it. Stops at the first failing step. A finished model isn't retrained
# (train refuses to overwrite last.pt) and generate skips images already on disk, so re-running after a
# failure picks up at the step that failed. A training stopped midway starts again from scratch (no resume).
# Usage: scripts/gan_pipeline.sh [--force] [CONFIG]     (default configs/generate/gan_es.yaml)
#        --force retrains from scratch and regenerates every image (replaces the model and images)
#        PY="python" scripts/gan_pipeline.sh ...   to use an activated venv instead of uv run
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
FORCE=""
if [ "${1:-}" = --force ]; then FORCE=--force; shift; fi
CONFIG="${1:-configs/generate/gan_es.yaml}"
PY="${PY:-uv run python}"
MODE=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['mode'])" "$CONFIG")

step() { echo; echo "== $1 =="; $PY -m "generation.gan.$1" --config "$CONFIG" "${@:2}"; }

step index
[ "$MODE" = gan_es ] && step check_pairs
MODEL_STATE=$($PY -c "import sys; from generation.gan.common import checkpoint, done_marker, load_gan_config as L
c = L(sys.argv[1]); print('done' if done_marker(c).exists() else 'stopped' if checkpoint(c).exists() else 'none')" "$CONFIG")
if [ -n "$FORCE" ]; then
  step train --force
elif [ "$MODEL_STATE" = done ]; then
  echo; echo "== train: already trained, skipping (--force retrains) =="
elif [ "$MODEL_STATE" = stopped ]; then
  echo; echo "== train: the last training was stopped before it finished; starting it again =="
  step train --force
  FORCE=--force   # a new model: images from an older one must be remade
else
  step train
fi
[ "$MODE" = gan_es ] && step evaluate
step generate $FORCE
step realism
echo; echo "GAN pipeline finished for $CONFIG."
