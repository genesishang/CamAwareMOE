#!/usr/bin/env bash
# Run every MobileNet baseline one after another: train each data version,
# then test it on ImageNet-ES. Each step logs to results/logs/<name>.log.
# If a step fails, the next one still runs.
#
# Start it in the background so it survives closing the terminal:
#     nohup bash scripts/run_baselines.sh > results/logs/run_baselines.log 2>&1 &
# Watch it:
#     tail -f results/logs/run_baselines.log          # which step is running
#     tail -f results/logs/train_clean.log            # one step in detail
# See the table (works part-way through too):
#     python scripts/collect_results.py && open results/baseline_results.md

cd "$(dirname "$0")/.." || exit 1
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
export SSL_CERT_FILE="${SSL_CERT_FILE:-$(python -m certifi 2>/dev/null)}"
export PYTHONUNBUFFERED=1
mkdir -p results/logs

failed=()

step() {
    local name="$1"; shift
    local log="results/logs/${name}.log"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START $name: $*"
    # caffeinate -i keeps the Mac from sleeping while the step runs.
    if caffeinate -i "$@" > "$log" 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] OK    $name"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAIL  $name (exit $?, see $log)"
        failed+=("$name")
    fi
}

step eval_pretrained python scripts/eval_es.py --pretrained-only
for mode in clean mixed flaws camera; do
    step "train_${mode}" python scripts/train_baseline.py --mode "$mode"
    step "eval_${mode}"  python scripts/eval_es.py --checkpoint "results/mobilenet_v3_${mode}/model.pt"
done

python scripts/collect_results.py > results/logs/collect_results.log 2>&1

if [ ${#failed[@]} -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, no failures"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, failed: ${failed[*]}"
fi
