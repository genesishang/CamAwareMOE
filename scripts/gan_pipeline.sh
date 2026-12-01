#!/bin/bash
# Every step for one GAN or diffusion config (generation.gan, generation.diffusion), in order:
#   index -> (check_pairs) -> train -> (evaluate, extra_checks, plot_settings: last.pt and every snapshot)
#   -> [sweep] -> generate -> realism -> {label_check}
# (...) camera modes only (gan_es, diff_es); [...] diff_vizwiz only (model/strength_sweep.png, to pick
# generate.strength); {...} sets on all 200 Tiny ImageNet classes (generate.classes: tiny). On the 5090, start it inside tmux (scripts/remote_gan.sh, or
# GANs in the remote UI); on Turing, scripts/slurm_gan.sh submits it. Stops at the first failing step. A
# trained model isn't retrained, a check whose result file is already in model/ isn't rerun (per checkpoint:
# eval_per_setting{_G_epochNN}.csv, extra_checks{...}.json, settings_scatter{...}.png; also check_pairs.png and
# strength_sweep.png), and generate skips images already on disk, so re-running picks up where it stopped.
# Training (a new model) deletes the old check results, so they're always redone for it. A training stopped
# midway starts again from scratch (no resume). A set holding Genesis's images (imported.json, from
# python -m generation.gan.import_sets) is never generated into, even with --force: realism and label_check run on his.
# Usage: scripts/gan_pipeline.sh [--force] [--train-only] [--per-class N --part K] [--settings S] [CONFIG]
#                                                         (default configs/generate/gan_es_v2.yaml)
#        --force       retrains from scratch and remakes every image (replaces the model and images)
#        --train-only  stops after training and the checks, before any image is made
#        --per-class N --part K   makes only part K (0, 1, 2, ...) of N clean images per class, into
#                      <output_dir>/<name>_pc<N>_p<K>/, inside the model's folder (parts never share a source
#                      image; the model is trained once)
#        --settings S  camera modes: the cameras to make images with (grid = manual settings, auto = auto-exposure)
#        A config's `sets:` list (diff_es) makes several sets from the one model, one after the other, unless
#        --per-class / --part / --settings pick a single one.
#        PY="python" scripts/gan_pipeline.sh ...   to use an activated venv instead of uv run
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
# Fewer out-of-memory errors from fragmented GPU memory (big diffusion models).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
FORCE=""
TRAIN_ONLY=""
PART=()
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do
  case "$1" in
    --force) FORCE=--force ;;
    --train-only) TRAIN_ONLY=1 ;;
    --per-class|--part|--settings)
      [ $# -ge 2 ] || { echo "$1 needs a value"; exit 2; }
      PART+=("$1" "$2"); shift ;;
    *) echo "Unknown option $1 (use --force, --train-only, --per-class N, --part K, --settings S)"; exit 2 ;;
  esac
  shift
done
CONFIG="${1:-configs/generate/gan_es_v2.yaml}"
PY="${PY:-uv run python}"
MODE=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['mode'])" "$CONFIG")
PAIRED=""
case "$MODE" in gan_es|diff_es) PAIRED=1 ;; esac

step() { echo; echo "== $* =="; $PY -m "generation.gan.$1" --config "$CONFIG" "${@:2}"; }
MODEL_DIR=$($PY -c "import sys; from generation.gan.common import load_gan_config, model_dir
print(model_dir(load_gan_config(sys.argv[1])))" "$CONFIG")
# check STEP RESULT_FILE [ARGS]: the step, unless model/RESULT_FILE is already there (made by this model: training
# deletes the old ones).
check() {
  local name="$1" result="$2"; shift 2
  if [ -f "$MODEL_DIR/$result" ]; then
    echo; echo "== $name${*:+ $*}: already done (model/$result), skipping =="
  else
    step "$name" "$@"
  fi
}

step index
[ -n "$PAIRED" ] && check check_pairs check_pairs.png
MODEL_STATE=$($PY -c "import sys; from generation.gan.common import load_gan_config, model_state
print(model_state(load_gan_config(sys.argv[1])))" "$CONFIG")
if [ -z "$FORCE" ] && [ "$MODEL_STATE" = changed ]; then
  echo; echo "The model in this run was trained with other settings than $CONFIG has now (model/train_config.json),"
  echo "e.g. before data.es_split. Retrain with --force (the images are then remade too), or use a new output_dir."
  exit 1
fi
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
if [ -n "$PAIRED" ]; then
  check evaluate eval_per_setting.csv
  check extra_checks extra_checks.json
  check plot_settings settings_scatter.png
  SNAPSHOTS=$($PY -c "import sys; from generation.gan.common import load_gan_config as L, snapshots
print(' '.join(p.name for p in snapshots(L(sys.argv[1]))))" "$CONFIG")
  for snap in $SNAPSHOTS; do
    tag="_${snap%.pt}"
    check evaluate "eval_per_setting$tag.csv" --checkpoint "$snap"
    check extra_checks "extra_checks$tag.json" --checkpoint "$snap"
    check plot_settings "settings_scatter$tag.png" --checkpoint "$snap"
  done
fi
if [ "$MODE" = diff_vizwiz ]; then
  if [ -f "$MODEL_DIR/strength_sweep.png" ]; then
    echo; echo "== sweep: already done (model/strength_sweep.png), skipping =="
  else
    echo; echo "== sweep (pick generate.strength from model/strength_sweep.png) =="
    $PY -m generation.diffusion.sweep --config "$CONFIG"
  fi
fi
if [ -n "$TRAIN_ONLY" ]; then
  echo; echo "Stopped before making images (--train-only). Run again without it to generate (from last.pt), or"
  echo "pick a snapshot: python -m generation.gan.generate --config $CONFIG --checkpoint G_epochNN.pt"
  exit 0
fi
make_set() {  # generate, realism and (Tiny-class sets) label_check for one set; args: part / settings flags
  step generate $FORCE "$@"
  step realism "$@"
  local set
  set=$($PY -c "import sys, argparse; from generation.gan.common import add_part_args, apply_part_args, images_dir, load_gan_config
p = argparse.ArgumentParser(); add_part_args(p); c = apply_part_args(load_gan_config(sys.argv[1]), p.parse_args(sys.argv[2:]))
print(images_dir(c) if c['generate'].get('classes') == 'tiny' else '')" "$CONFIG" "$@")
  if [ -n "$set" ]; then
    echo; echo "== label_check =="
    $PY -m generation.label_check --set "$set" ${LABEL_CHECK_FLAGS:-}
  fi
}
# The config's sets: list (e.g. diff_es: manual part 0, then auto part 1), unless --per-class / --part /
# --settings name one set.
SETS=""
[ ${#PART[@]} -eq 0 ] && SETS=$($PY -c "import sys, yaml
for s in yaml.safe_load(open(sys.argv[1])).get('sets') or []:
    print(' '.join(f'--{k.replace(\"_\", \"-\")} {v}' for k, v in s.items()))" "$CONFIG")
if [ -n "$SETS" ]; then
  while read -r flags; do
    # shellcheck disable=SC2086
    make_set $flags
  done <<< "$SETS"
else
  make_set ${PART[@]+"${PART[@]}"}
fi
echo; echo "Pipeline finished for $CONFIG."
