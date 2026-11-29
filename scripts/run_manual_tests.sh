#!/usr/bin/env bash
# ES-test manual settings (54,000 photos) for pretrained-only and every tiny+es
# model (best.pt). Writes test_summary_manual.json next to each checkpoint, so the
# earlier test_summary.json is kept; collect_results.py adds the column.
#
#     nohup bash scripts/run_manual_tests.sh > results/logs/run_manual_tests.log 2>&1 &
#     WAIT_FOR_PLAN=1 ...   first wait until scripts/run_plan.sh has finished

cd "$(dirname "$0")/.." || exit 1
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
export SSL_CERT_FILE="${SSL_CERT_FILE:-$(python -m certifi 2>/dev/null)}"
export PYTHONUNBUFFERED=1
mkdir -p results/logs

if [ -n "${WAIT_FOR_PLAN:-}" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] waiting for run_plan.sh"
    while pgrep -f "scripts/run_plan.sh" > /dev/null; do sleep 60; done
fi

failed=()
step() {
    local name="$1"; shift
    local log="results/logs/${name}.log"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START $name"
    if caffeinate -i -s "$@" > "$log" 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] OK    $name"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAIL  $name (see $log)"
        failed+=("$name")
    fi
}

step manual_pretrained python scripts/eval_es.py --pretrained-only --tests es_test_manual --tag manual
for mode in clean mixed flaws camera; do
    for seed in 0 1 2; do
        ckpt="results/mobilenet_v3_tiny+es_${mode}_s${seed}/best.pt"
        if [ -f "$ckpt" ]; then
            step "manual_${mode}_s${seed}" python scripts/eval_es.py --checkpoint "$ckpt" \
                --tests es_test_manual --tag manual
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP  manual_${mode}_s${seed} (no $ckpt)"
        fi
    done
done

python scripts/collect_results.py > results/logs/collect_results.log 2>&1
if [ ${#failed[@]} -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, no failures"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE, failed: ${failed[*]}"
fi
