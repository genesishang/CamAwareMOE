#!/usr/bin/env bash
# The MobileNet baseline plan (results/mobilenet_baselines/), in priority order. Each step logs to
# <data root>/runs/baselines/logs/<name>.log; if a step fails the next one still runs; the table is
# rebuilt at the end. Needs the index: uv run python -m baselines.index (once).
#
#     nohup scripts/baselines_plan.sh > baselines_plan.log 2>&1 &
#     ONLY=flaws scripts/baselines_plan.sh        # only the steps whose name contains "flaws"
#     STEPS=manual scripts/baselines_plan.sh      # only the ES-test manual tests (54,000 photos each)
#
# 1. pretrained only: ES-test auto (10,000) + VizWiz (2,397) + ES-tune
# 2. tiny+es clean and mixed, seeds 0, 1, 2
# 3. tiny+es flaws and camera, seed 0
# 4. extra seeds: flaws and camera, seeds 1, 2
# 5. ES-test manual for pretrained-only and every tiny+es best.pt (test_summary_manual.json)
# Training: baselines.train defaults (index splits, tiny+es, 50% ES per batch, 5 epochs, best.pt by
# ES-tune auto, calibrated camera model). Tests use best.pt. Finished steps are skipped on a re-run
# (a run with summary.json, a test with its test_summary file); FORCE=1 redoes them.
# On a Mac the steps run under caffeinate, so it doesn't sleep.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
PY=(uv run --quiet python)
RUNS=$("${PY[@]}" -c 'from baselines.common import runs_dir; print(runs_dir())') || exit 1
LOGS="$RUNS/logs"
mkdir -p "$LOGS"
STEPS="${STEPS:-train,manual}"
TESTS="es_test_auto,vizwiz"
AWAKE=()
command -v caffeinate > /dev/null && AWAKE=(caffeinate -i -s)

failed=()
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

step() {  # name done-file command...
    local name="$1" done="$2"; shift 2
    case "$name" in *"${ONLY:-}"*) ;; *) return ;; esac
    if [ -z "${FORCE:-}" ] && [ -f "$done" ]; then
        echo "[$(stamp)] SKIP  $name (done: $done)"
        return
    fi
    local log="$LOGS/${name}.log"
    echo "[$(stamp)] START $name: $*"
    local rc=0
    ${AWAKE[@]+"${AWAKE[@]}"} "$@" > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "[$(stamp)] OK    $name"
    else
        echo "[$(stamp)] FAIL  $name (exit $rc, see $log)"
        failed+=("$name")
    fi
}

train_and_test() {  # mode seed
    local run="$RUNS/mobilenet_v3_tiny+es_$1_s$2"
    step "train_$1_s$2" "$run/summary.json" "${PY[@]}" -m baselines.train --mode "$1" --seed "$2"
    step "test_$1_s$2" "$run/test_summary.json" "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests "$TESTS"
}

case ",$STEPS," in *,train,*)
    step test_pretrained "$RUNS/pretrained_only/test_summary.json" \
        "${PY[@]}" -m baselines.test --pretrained-only --tests "$TESTS,es_tune"
    for seed in 0 1 2; do  # seed by seed, so partial results stay balanced
        train_and_test clean "$seed"
        train_and_test mixed "$seed"
    done
    train_and_test flaws 0
    train_and_test camera 0
    for seed in 1 2; do
        train_and_test flaws "$seed"
        train_and_test camera "$seed"
    done
;; esac

case ",$STEPS," in *,manual,*)
    step manual_pretrained "$RUNS/pretrained_only/test_summary_manual.json" \
        "${PY[@]}" -m baselines.test --pretrained-only --tests es_test_manual --tag manual
    for mode in clean mixed flaws camera; do
        for seed in 0 1 2; do
            run="$RUNS/mobilenet_v3_tiny+es_${mode}_s${seed}"
            if [ -f "$run/best.pt" ]; then
                step "manual_${mode}_s${seed}" "$run/test_summary_manual.json" \
                    "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual --tag manual
            fi
        done
    done
;; esac

"${PY[@]}" -m baselines.collect > "$LOGS/collect.log" 2>&1 || failed+=(collect)

if [ ${#failed[@]} -eq 0 ]; then
    echo "[$(stamp)] ALL DONE, no failures. Table: $RUNS/baseline_results.md"
else
    echo "[$(stamp)] ALL DONE, failed: ${failed[*]}"
    exit 1
fi
