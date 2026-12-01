#!/usr/bin/env bash
# The MobileNet baseline plan (results/mobilenet_baselines/), in priority order. Each step logs to
# <data root>/runs/baselines/logs/<name>.log; if a step fails the next one still runs; the table is
# rebuilt at the end. Needs the index: uv run python -m baselines.index (once). The remote UI's
# Experiments → Tiny ImageNet baselines → Run the plan starts it in tmux (scripts/remote_baselines.sh).
#
#     nohup scripts/baselines_plan.sh > baselines_plan.log 2>&1 &
#     JOBS=3 scripts/baselines_plan.sh            # 3 models at a time (see below)
#     ONLY=flaws scripts/baselines_plan.sh        # only the steps whose name contains "flaws"
#     ONLY=_s0 scripts/baselines_plan.sh          # one seed per mode
#     STEPS=train scripts/baselines_plan.sh       # skip the ES-test manual tests (54,000 photos each)
#     STEPS=manual scripts/baselines_plan.sh      # only the ES-test manual tests
#
# 1. pretrained only: ES-test auto (10,000) + VizWiz (2,397) + ES-tune (and ES-test manual)
# 2. the 12 models, in this order: clean and mixed for seeds 0, 1, 2, then flaws and camera for seeds 0, 1, 2.
#    Each model: train, test (ES-test auto + VizWiz), then ES-test manual (test_summary_manual.json).
# 3. the table (python -m baselines.collect)
# JOBS=N runs N models at a time (default 1): they're independent (own seed, own folder), so the results are the
# same as one at a time. A MobileNet run needs ~6-10 GB of GPU memory, so 2-3 fit a 32 GB card; the limit is the
# CPU, which decodes and damages the images. WORKERS (image-loading processes per step) defaults to the cores / JOBS,
# between 2 and 8.
# Training: baselines.train defaults (index splits, tiny+es, 50% ES per batch, 5 epochs, best.pt by
# ES-tune auto, calibrated camera model). Tests use best.pt. Finished steps are skipped on a re-run
# (a run with summary.json, a test with its test_summary file); FORCE=1 redoes them.
# On a Mac the steps run under caffeinate, so it doesn't sleep. BASELINES_PY replaces "uv run --quiet python".
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
# shellcheck disable=SC2206
PY=(${BASELINES_PY:-uv run --quiet python})
RUNS=$("${PY[@]}" -c 'from baselines.common import runs_dir; print(runs_dir())') || exit 1
LOGS="$RUNS/logs"
mkdir -p "$LOGS"
STEPS="${STEPS:-train,manual}"
JOBS="${JOBS:-1}"
case "$JOBS" in ''|*[!0-9]*|0) echo "JOBS must be a whole number from 1 up, not '$JOBS'"; exit 2 ;; esac
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)
WORKERS="${WORKERS:-$(( CORES / JOBS ))}"
[ "$WORKERS" -gt 8 ] && WORKERS=8
[ "$WORKERS" -lt 2 ] && WORKERS=2
TESTS="es_test_auto,vizwiz"
AWAKE=()
command -v caffeinate > /dev/null && AWAKE=(caffeinate -i -s)
# Failed steps, one per line: a file, because parallel models run in subshells.
FAILED="$LOGS/.failed.$$"
: > "$FAILED"
trap 'rm -f "$FAILED"' EXIT

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
wants() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }

step() {  # name done-file command...
    local name="$1" done="$2"; shift 2
    case "$name" in *"${ONLY:-}"*) ;; *) return 0 ;; esac
    if [ -z "${FORCE:-}" ] && [ -f "$done" ]; then
        echo "[$(stamp)] SKIP  $name (done: $done)"
        return 0
    fi
    local log="$LOGS/${name}.log"
    echo "[$(stamp)] START $name: $*"
    local rc=0
    ${AWAKE[@]+"${AWAKE[@]}"} "$@" > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "[$(stamp)] OK    $name"
    else
        echo "[$(stamp)] FAIL  $name (exit $rc, see $log)"
        echo "$name" >> "$FAILED"
        return 1
    fi
}

model() {  # mode seed: everything for one model, in order (a failed training skips its tests)
    local run="$RUNS/mobilenet_v3_tiny+es_$1_s$2"
    if wants train; then
        step "train_$1_s$2" "$run/summary.json" \
            "${PY[@]}" -m baselines.train --mode "$1" --seed "$2" --workers "$WORKERS" || return 0
        step "test_$1_s$2" "$run/test_summary.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests "$TESTS" --workers "$WORKERS"
    fi
    if wants manual && [ -f "$run/best.pt" ]; then
        step "manual_$1_s$2" "$run/test_summary_manual.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual --tag manual --workers "$WORKERS"
    fi
}

echo "[$(stamp)] plan: STEPS=$STEPS, $JOBS model(s) at a time, $WORKERS image-loading workers each ($CORES cores)"
if wants train; then
    step test_pretrained "$RUNS/pretrained_only/test_summary.json" \
        "${PY[@]}" -m baselines.test --pretrained-only --tests "$TESTS,es_tune" --workers "$WORKERS"
fi
if wants manual; then
    step manual_pretrained "$RUNS/pretrained_only/test_summary_manual.json" \
        "${PY[@]}" -m baselines.test --pretrained-only --tests es_test_manual --tag manual --workers "$WORKERS"
fi

# Seed by seed, so partial results stay balanced; JOBS of them at a time.
for job in clean:0 mixed:0 clean:1 mixed:1 clean:2 mixed:2 flaws:0 camera:0 flaws:1 camera:1 flaws:2 camera:2; do
    if [ "$JOBS" -eq 1 ]; then
        model "${job%:*}" "${job#*:}"
    else
        while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
        model "${job%:*}" "${job#*:}" &
    fi
done
wait

"${PY[@]}" -m baselines.collect > "$LOGS/collect.log" 2>&1 || echo collect >> "$FAILED"

failed=$(tr '\n' ' ' < "$FAILED")
if [ -z "$failed" ]; then
    echo "[$(stamp)] ALL DONE, no failures. Table: $RUNS/baseline_results.md"
else
    echo "[$(stamp)] ALL DONE, failed: $failed"
    exit 1
fi
