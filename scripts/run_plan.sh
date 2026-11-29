#!/usr/bin/env bash
# The baseline plan, in priority order. Each step logs to results/logs/<name>.log;
# if a step fails the next one still runs; the table is rebuilt at the end.
#
#     nohup bash scripts/run_plan.sh > results/logs/run_plan.log 2>&1 &
#     tail -f results/logs/run_plan.log            # which step is running
#     tail -f results/logs/train_clean_s0.log      # one step in detail
#     python scripts/collect_results.py && open results/baseline_results.md
#
# 1. pretrained only: ES-test auto (10,000) + VizWiz (2,397) + ES-tune
# 2. tiny+es clean and mixed, seeds 0, 1, 2
# 3. tiny+es flaws and camera, seed 0
# 4. old Tiny-only checkpoints (results/tiny_only_sample100/) re-tested, no training
# 5. extra seeds: flaws and camera, seeds 1, 2
# Training: train_baseline.py defaults (team index splits, tiny+es, 50% ES per
# batch, 5 epochs, best.pt by ES-tune auto, calibrated camera model). Tests use best.pt.
# Set ONLY=<step-name-pattern> to run a subset, e.g. ONLY=flaws.

cd "$(dirname "$0")/.." || exit 1
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
export SSL_CERT_FILE="${SSL_CERT_FILE:-$(python -m certifi 2>/dev/null)}"
export PYTHONUNBUFFERED=1
mkdir -p results/logs

failed=()
TESTS="es_test_auto,vizwiz"

step() {
    local name="$1"; shift
    if [ -n "${ONLY:-}" ] && [[ "$name" != *$ONLY* ]]; then return; fi
    local log="results/logs/${name}.log"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START $name: $*"
    # caffeinate: keep the Mac awake while the step runs (-s: also on AC power).
    if caffeinate -i -s "$@" > "$log" 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] OK    $name"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAIL  $name (exit $?, see $log)"
        failed+=("$name")
    fi
}

train_and_test() {  # mode seed
    local run="mobilenet_v3_tiny+es_$1_s$2"
    step "train_$1_s$2" python scripts/train_baseline.py --mode "$1" --seed "$2"
    step "test_$1_s$2"  python scripts/eval_es.py --checkpoint "results/$run/best.pt" --tests "$TESTS"
}

# 1. no training
step test_pretrained python scripts/eval_es.py --pretrained-only --tests "$TESTS,es_tune"

# 2. clean and mixed, three seeds (seed by seed, so partial results stay balanced)
for seed in 0 1 2; do
    train_and_test clean "$seed"
    train_and_test mixed "$seed"
done

# 3. flaws and camera, seed 0
train_and_test flaws 0
train_and_test camera 0

# 4. old Tiny-only checkpoints on the full tests
for mode in clean mixed flaws camera; do
    step "test_old_tiny_${mode}" python scripts/eval_es.py \
        --checkpoint "results/tiny_only_sample100/mobilenet_v3_${mode}/model.pt" --tests "$TESTS,es_tune"
done

# 5. extra seeds
for seed in 1 2; do
    train_and_test flaws "$seed"
    train_and_test camera "$seed"
done

python scripts/collect_results.py > results/logs/collect_results.log 2>&1

if [ ${#failed[@]} -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, no failures"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, failed: ${failed[*]}"
fi
