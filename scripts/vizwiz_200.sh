#!/usr/bin/env bash
# VizWiz over all 200 Tiny-ImageNet classes (EXPERIMENT_CHOICES.md 12.11), for every finished run: a new test next to
# the 55-class VizWiz score, which is left as it is. The same 2,397 photos; the model may pick any of the 200 classes.
# Writes test_summary_vizwiz200.json / test_predictions_vizwiz200.csv in each run folder, then rebuilds the table
# (column "VizWiz % (200 classes)"). Runs that already have it are skipped (FORCE=1 redoes them); runs without
# best.pt yet are skipped too, so run it again once they finish. Logs to <runs>/logs/vizwiz200_<run>.log.
#
#     tmux new -d -s vizwiz200 'scripts/vizwiz_200.sh 2>&1 | tee vizwiz_200.log'
#     ONLY=d_s scripts/vizwiz_200.sh      # only run folders whose name contains "d_s" (e.g. the MoE rows)
#     WORKERS=8 scripts/vizwiz_200.sh     # image-loading processes (default 4)
# BASELINES_PY replaces "uv run --quiet python".
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
# shellcheck disable=SC2206
PY=(${BASELINES_PY:-uv run --quiet python})
RUNS=$("${PY[@]}" -c 'from baselines.common import runs_dir; print(runs_dir())') || exit 1
[ -d "$RUNS" ] || { echo "No runs folder at $RUNS"; exit 1; }
LOGS="$RUNS/logs"
mkdir -p "$LOGS"
WORKERS="${WORKERS:-4}"
TAG=vizwiz200
done_n=0; skipped=0; failed=()

for folder in "$RUNS"/*/; do
    folder="${folder%/}"
    name="$(basename "$folder")"
    case "$name" in smoke*|logs) continue ;; esac
    [ -n "${ONLY:-}" ] && [[ "$name" != *"$ONLY"* ]] && continue
    case "$name" in
        pretrained_only) src=(--pretrained-only --model mobilenet_v3) ;;
        pretrained_only_*) src=(--pretrained-only --model "${name#pretrained_only_}") ;;
        *) [ -f "$folder/best.pt" ] || continue
           src=(--checkpoint "$folder/best.pt") ;;
    esac
    if [ -f "$folder/test_summary_$TAG.json" ] && [ -z "${FORCE:-}" ]; then
        skipped=$((skipped + 1)); continue
    fi
    echo "[$(date '+%H:%M:%S')] $name"
    if "${PY[@]}" -m baselines.test "${src[@]}" --tests vizwiz_200 --tag "$TAG" --workers "$WORKERS" \
            > "$LOGS/${TAG}_$name.log" 2>&1; then
        tail -n 2 "$LOGS/${TAG}_$name.log" | head -n 1
        done_n=$((done_n + 1))
    else
        echo "  failed: see $LOGS/${TAG}_$name.log"
        failed+=("$name")
    fi
done

echo "Tested $done_n, already had it $skipped, failed ${#failed[@]}${failed:+: ${failed[*]}}"
"${PY[@]}" -m baselines.collect
[ ${#failed[@]} -eq 0 ]
