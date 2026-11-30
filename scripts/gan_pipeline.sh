#!/bin/bash
# Every GAN step for one config, in order:
#   index -> (check_pairs) -> train -> (evaluate, extra_checks, plot_settings: last.pt and every snapshot)
#   -> generate -> realism
# The parenthesised steps run for gan_es only. On the 5090, start it inside tmux (scripts/remote_gan.sh, or
# GANs in the remote UI); on Turing, scripts/slurm_gan.sh submits it. Stops at the first failing step. A
# trained model isn't retrained and generate skips images already on disk, so re-running after a failure picks
# up at the step that failed. A training stopped midway starts again from scratch (no resume).
# Usage: scripts/gan_pipeline.sh [--force] [--train-only] [--per-class N --part K] [CONFIG]
#                                                         (default configs/generate/gan_es.yaml)
#        --force       retrains from scratch and remakes every image (replaces the model and images)
#        --train-only  stops after training and the checks, before any image is made
#        --per-class N --part K   makes only part K (0, 1, 2, ...) of N clean images per class, into
#                      <output_dir>_pc<N>_p<K>/ (parts never share a source image; the model is trained once)
#        PY="python" scripts/gan_pipeline.sh ...   to use an activated venv instead of uv run
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
FORCE=""
TRAIN_ONLY=""
PART=()
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do
  case "$1" in
    --force) FORCE=--force ;;
    --train-only) TRAIN_ONLY=1 ;;
    --per-class|--part)
      [ $# -ge 2 ] || { echo "$1 needs a number"; exit 2; }
      PART+=("$1" "$2"); shift ;;
    *) echo "Unknown option $1 (use --force, --train-only, --per-class N, --part K)"; exit 2 ;;
  esac
  shift
done
CONFIG="${1:-configs/generate/gan_es.yaml}"
PY="${PY:-uv run python}"
MODE=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['mode'])" "$CONFIG")

step() { echo; echo "== $* =="; $PY -m "generation.gan.$1" --config "$CONFIG" "${@:2}"; }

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
if [ "$MODE" = gan_es ]; then
  step evaluate
  step extra_checks
  step plot_settings
  SNAPSHOTS=$($PY -c "import sys; from generation.gan.common import load_gan_config as L, snapshots
print(' '.join(p.name for p in snapshots(L(sys.argv[1]))))" "$CONFIG")
  for snap in $SNAPSHOTS; do
    step evaluate --checkpoint "$snap"
    step extra_checks --checkpoint "$snap"
    step plot_settings --checkpoint "$snap"
  done
fi
if [ -n "$TRAIN_ONLY" ]; then
  echo; echo "Stopped before making images (--train-only). Run again without it to generate (from last.pt), or"
  echo "pick a snapshot: python -m generation.gan.generate --config $CONFIG --checkpoint G_epochNN.pt"
  exit 0
fi
step generate $FORCE ${PART[@]+"${PART[@]}"}
step realism ${PART[@]+"${PART[@]}"}
echo; echo "GAN pipeline finished for $CONFIG."
