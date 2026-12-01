#!/usr/bin/env bash
# The experiment table (EXPERIMENT_CHOICES.md 12), everything but the MoE rows (2d, 3d, 4d, 8, 9: the MoE isn't built
# yet). Each step logs to <data root>/runs/baselines/logs/<name>.log; if a step fails the next one still runs; the
# table is rebuilt at the end. Needs the index: uv run python -m baselines.index (once). The remote UI's
# Experiments → Tiny ImageNet baselines → Run the plan starts it in tmux (scripts/remote_baselines.sh).
#
#     nohup scripts/baselines_plan.sh > baselines_plan.log 2>&1 &
#     JOBS=3 scripts/baselines_plan.sh            # 3 models at a time (see below)
#     OPTIONAL=1 scripts/baselines_plan.sh        # also the optional rows 10 and 13
#     ONLY=3a scripts/baselines_plan.sh           # only the steps whose name contains "3a"
#     ONLY=_s0 scripts/baselines_plan.sh          # one seed per row
#     STEPS=train scripts/baselines_plan.sh       # skip the ES-test manual tests (54,000 photos each)
#     STEPS=manual scripts/baselines_plan.sh      # only the ES-test manual tests
#
# 1. Row 1, pretrained only (1a ResNet-50, 1b ResNet-152, 1c MobileNetV3): ES-test auto (10,000) + VizWiz (2,397) +
#    ES-tune (and ES-test manual).
# 2. Row 5's hand-damaged copies of the 90k Tiny training photos (baselines.export --modes mixed: the same damage
#    as training), once.
# 3. Every trained row, seed 0 for all of them, then seed 1, then seed 2 (partial results stay balanced). Each run:
#    train, test (ES-test auto + VizWiz), then ES-test manual (test_summary_manual.json).
#    All train on Tiny ImageNet train (90k, damaged by the mode) + the ES training scenes (manual and auto photos,
#    never damaged); "our damage" is --mode mixed. Run folders: exp<row>_<model>_s<seed>.
#      2a-c   real only                                                 ResNet-50 / ResNet-152 / MobileNetV3
#      3a-c   + the GAN set (Genesis's 3 parts x 30k)
#      4a-c   + the diffusion set (3 parts x 30k)
#      5      + the same 90k photos with our hand-coded damage           ResNet-50
#      6a-c   + the GAN set, framing / rotation / obscured added on the fly (--extra-mode geometric)
#      7a-c   + the diffusion set, the same
#      11     AugMix in place of our damage                              ResNet-50
#      12     our damage, then AugMix
#    OPTIONAL=1 adds:
#      10a-f  + one 30k part (a-c: GAN manual / auto / VizWiz look; d-f: the same from diffusion)   ResNet-50
#      13b-c  AugMix in place of our damage                              ResNet-152 / MobileNetV3
#    The rows and their sets are in configs/baselines/experiment_table.txt.
#    A row whose sets aren't finished yet (no index_train.csv in the set's folder) waits: it's listed at the end and
#    not counted as a failure; run the plan again once they're made.
# 4. The table (python -m baselines.collect).
# JOBS=N runs N models at a time (default 1): they're independent (own seed, own folder), so the results are the
# same as one at a time. A MobileNet run needs ~6-10 GB of GPU memory (ResNet-152 more), so 2-3 fit a 32 GB card; the
# limit is the CPU, which decodes and damages the images. WORKERS (image-loading processes per step) defaults to the
# cores / JOBS, between 2 and 8.
# Training: baselines.train defaults (index splits, tiny+es, 50% ES per batch, 5 epochs, best.pt by ES-tune auto,
# calibrated camera model). Tests use best.pt. Finished steps are skipped on a re-run (a run with summary.json, a
# test with its test_summary file); FORCE=1 redoes them.
# Progress: python -m baselines.progress (--watch to keep it up to date; remote_baselines.sh shows it above the plan)
# reads <logs>/plan_state and <logs>/status/<step>, which every step writes.
# On a Mac the steps run under caffeinate, so it doesn't sleep. BASELINES_PY replaces "uv run --quiet python".
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
# shellcheck disable=SC2206
PY=(${BASELINES_PY:-uv run --quiet python})
{ read -r RUNS; read -r DATA; } < <("${PY[@]}" -c 'from baselines.common import runs_dir
from camawaremoe.utils.paths import data_root
print(runs_dir()); print(data_root())') || exit 1
[ -n "${RUNS:-}" ] && [ -n "${DATA:-}" ] || { echo "Couldn't find the runs and data folders"; exit 1; }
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
# Failed and waiting steps, one per line: files, because parallel models run in subshells.
FAILED="$LOGS/.failed.$$"
WAITING="$LOGS/.waiting.$$"
: > "$FAILED"
: > "$WAITING"
trap 'rm -f "$FAILED" "$WAITING"' EXIT

# The rows and the sets they train on: configs/baselines/experiment_table.txt (python -m baselines.progress reads it too).
TABLE="${TABLE:-configs/baselines/experiment_table.txt}"
PRETRAINED=()   # "row model"
REQUIRED=()     # "row model mode extra-sets extra-damage", the sets as paths under the data root
OPTIONAL_ROWS=()
HAND_ROWS=()    # rows that train on HAND, which the plan makes itself
HAND=""
set_paths() {  # set names joined by commas (or -) -> their paths joined by commas
    [ "$1" = "-" ] && { echo "-"; return; }
    local name var out=""
    IFS=, read -r -a names <<< "$1"
    for name in "${names[@]}"; do
        var="SET_$name"
        [ -n "${!var:-}" ] || { echo "$TABLE: unknown set $name" >&2; exit 2; }
        out="${out:+$out,}${!var}"
    done
    echo "$out"
}
while read -r kind a b c d e f _; do
    case "$kind" in
        set) printf -v "SET_$a" '%s' "$b"; [ "$a" = HAND ] && HAND="$b" ;;
        pretrained) PRETRAINED+=("$a $b") ;;
        row)
            extra=$(set_paths "$d") || exit 2
            case ",$d," in *,HAND,*) HAND_ROWS+=("$a") ;; esac
            if [ "${f:-}" = optional ]; then OPTIONAL_ROWS+=("$a $b $c $extra $e"); else REQUIRED+=("$a $b $c $extra $e"); fi ;;
        ''|'#'*) ;;
        *) echo "$TABLE: unknown line '$kind $a ...'"; exit 2 ;;
    esac
done < <(sed 's/#.*//' "$TABLE")
EXPERIMENTS=("${REQUIRED[@]}")
[ -n "${OPTIONAL:-}" ] && EXPERIMENTS+=(${OPTIONAL_ROWS[@]+"${OPTIONAL_ROWS[@]}"})

# For python -m baselines.progress: how this plan runs, and each step's state in status/<step>
# ("running <start>", "ok <start> <end>" or "fail <exit code> <start> <end>", start and end in seconds).
STATUS="$LOGS/status"
mkdir -p "$STATUS"
printf 'pid=%s\nstarted=%s\njobs=%s\nsteps=%s\noptional=%s\n' "$$" "$(date +%s)" "$JOBS" "$STEPS" "${OPTIONAL:-}" \
    > "$LOGS/plan_state"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
wants() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }
selected() { case "$1" in *"${ONLY:-}"*) return 0 ;; esac; return 1; }

step() {  # name done-file command...
    local name="$1" done="$2"; shift 2
    selected "$name" || return 0
    if [ -z "${FORCE:-}" ] && [ -f "$done" ]; then
        echo "[$(stamp)] SKIP  $name (done: $done)"
        return 0
    fi
    local log="$LOGS/${name}.log" t0
    t0=$(date +%s)
    echo "running $t0" > "$STATUS/$name"
    echo "[$(stamp)] START $name: $*"
    local rc=0
    ${AWAKE[@]+"${AWAKE[@]}"} "$@" > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "ok $t0 $(date +%s)" > "$STATUS/$name"
        echo "[$(stamp)] OK    $name"
    else
        echo "fail $rc $t0 $(date +%s)" > "$STATUS/$name"
        echo "[$(stamp)] FAIL  $name (exit $rc, see $log)"
        echo "$name" >> "$FAILED"
        return 1
    fi
}

missing_sets() {  # comma-separated sets: those not finished yet
    local set out=()
    IFS=, read -r -a sets <<< "$1"
    for set in "${sets[@]}"; do
        case "$set" in
            *.csv) [ -f "$DATA/$set" ] || out+=("$set") ;;
            *) [ -f "$DATA/$set/index_train.csv" ] || out+=("$set") ;;
        esac
    done
    echo "${out[*]+"${out[*]}"}"
}

model() {  # row model mode extra extra-mode seed: everything for one run, in order (a failed training skips its tests)
    local row="$1" arch="$2" mode="$3" extra="$4" extra_mode="$5" seed="$6"
    local run="$RUNS/exp${row}_${arch}_s${seed}" tag="${row}_s${seed}"
    local args=(--experiment "$row" --model "$arch" --mode "$mode" --seed "$seed" --workers "$WORKERS")
    if [ "$extra" != "-" ]; then
        args+=(--extra "$extra" --extra-mode "$extra_mode")
        if wants train && [ ! -f "$run/summary.json" ] && selected "train_$tag"; then
            local gaps
            gaps=$(missing_sets "$extra")
            if [ -n "$gaps" ]; then
                echo "[$(stamp)] WAIT  train_$tag: not made yet: $gaps"
                echo "train_$tag" >> "$WAITING"
                return 0
            fi
        fi
    fi
    if wants train; then
        step "train_$tag" "$run/summary.json" "${PY[@]}" -m baselines.train "${args[@]}" || return 0
        step "test_$tag" "$run/test_summary.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests "$TESTS" --workers "$WORKERS"
    fi
    if wants manual && [ -f "$run/best.pt" ]; then
        step "manual_$tag" "$run/test_summary_manual.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual --tag manual --workers "$WORKERS"
    fi
}

echo "[$(stamp)] plan: STEPS=$STEPS, ${#EXPERIMENTS[@]} rows x 3 seeds, $JOBS model(s) at a time," \
     "$WORKERS image-loading workers each ($CORES cores)"
for pre in "${PRETRAINED[@]}"; do
    read -r row arch <<< "$pre"
    folder=pretrained_only
    [ "$arch" = mobilenet_v3 ] || folder="pretrained_only_$arch"
    if wants train; then
        step "test_$row" "$RUNS/$folder/test_summary.json" \
            "${PY[@]}" -m baselines.test --pretrained-only --model "$arch" --tests "$TESTS,es_tune" --workers "$WORKERS"
    fi
    if wants manual; then
        step "manual_$row" "$RUNS/$folder/test_summary_manual.json" \
            "${PY[@]}" -m baselines.test --pretrained-only --model "$arch" --tests es_test_manual --tag manual \
            --workers "$WORKERS"
    fi
done
# HAND, the hand-damaged copies (CPU only), whenever a training on it is picked (ONLY=_s0 too).
need_hand=""
for row in ${HAND_ROWS[@]+"${HAND_ROWS[@]}"}; do
    for seed in 0 1 2; do selected "train_${row}_s$seed" && need_hand=1; done
done
if wants train && [ -n "$need_hand" ]; then
    ONLY="" step export_hand "$DATA/$HAND" "${PY[@]}" -m baselines.export --modes mixed --roles train
fi

# Seed 0 of every row, then seed 1, then seed 2; the optional rows after all of those.
QUEUE=()
for seed in 0 1 2; do for e in "${REQUIRED[@]}"; do QUEUE+=("$e $seed"); done; done
if [ -n "${OPTIONAL:-}" ]; then
    for seed in 0 1 2; do for e in ${OPTIONAL_ROWS[@]+"${OPTIONAL_ROWS[@]}"}; do QUEUE+=("$e $seed"); done; done
fi
for e in "${QUEUE[@]}"; do
    # shellcheck disable=SC2086
    set -- $e
    if [ "$JOBS" -eq 1 ]; then
        model "$@"
    else
        while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
        model "$@" &
    fi
done
wait

"${PY[@]}" -m baselines.collect > "$LOGS/collect.log" 2>&1 || echo collect >> "$FAILED"

failed=$(tr '\n' ' ' < "$FAILED")
waiting=$(tr '\n' ' ' < "$WAITING")
[ -n "$waiting" ] && echo "[$(stamp)] Waiting for their sets (run the plan again once they're made): $waiting"
if [ -z "$failed" ]; then
    echo "[$(stamp)] ALL DONE, no failures. Table: $RUNS/baseline_results.md"
else
    echo "[$(stamp)] ALL DONE, failed: $failed"
    exit 1
fi
