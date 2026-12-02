#!/usr/bin/env bash
# The experiment table (EXPERIMENT_CHOICES.md 12), everything but the MoE rows (2d, 3d, 4d, 8, 9: the MoE isn't built
# yet). Each step logs to <data root>/runs/baselines/logs/<name>.log; if a step fails the next one still runs; the
# table is rebuilt at the end. Needs the index: uv run python -m baselines.index (once). The remote UI's
# Experiments → Tiny ImageNet baselines → Run the plan starts it in tmux (scripts/remote_baselines.sh).
#
#     nohup scripts/baselines_plan.sh > baselines_plan.log 2>&1 &
#     JOBS=1 scripts/baselines_plan.sh            # one run at a time (default: up to 4, see below)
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
# 3. Every trained row: wave 1 (rows 2-13) seed 0 for all of them, then seed 1, then seed 2 (partial results stay
#    balanced); then wave 2 (rows 14-20, seed 0 only). ResNet-152 runs go after every other run (the table's
#    gpu: last). Each run: train, test (ES-test auto + VizWiz), then ES-test manual (test_summary_manual.json).
#    All train on Tiny ImageNet train (90k, damaged by the mode) + the ES training scenes (manual and auto photos,
#    never damaged); "our damage" is --mode mixed, "clean" is --mode clean. Run folders: exp<row>_<model>_s<seed>.
#      2a-c   real only                                                 ResNet-50 / ResNet-152 / MobileNetV3
#      3a-c   + the GAN set (Genesis's 3 parts x 30k)
#      4a-c   + the diffusion set (3 parts x 30k)
#      5      + the same 90k photos with our hand-coded damage           ResNet-50
#      6a-c   + the GAN set, framing / rotation / obscured added on the fly (--extra-mode geometric)
#      7a-c   + the diffusion set, the same
#      11     AugMix in place of our damage                              ResNet-50
#      12     our damage, then AugMix
#    Wave 2, clean mode (no damage on Tiny), seed 0 only:
#      14a-c  real only                                                 ResNet-50 / ResNet-152 / MobileNetV3
#      15a-c  + the GAN set
#      16a-c  + the diffusion set
#      19a-c  + the same 90k Tiny photos again, clean (a check: should match 14)
#      20a-c  + row 5's 90k hand-damaged copies
#    OPTIONAL=1 adds:
#      10a-f  + one 30k part (a-c: GAN manual / auto / VizWiz look; d-f: the same from diffusion)   ResNet-50
#      13b-c  AugMix in place of our damage                              ResNet-152 / MobileNetV3
#      17a-c  clean, + the GAN set with geometric damage (seed 0)
#      18a-c  clean, + the diffusion set with geometric damage (seed 0)
#    The rows and their sets are in configs/baselines/experiments.yaml (python -m baselines.table shows them).
#    A row whose sets aren't finished yet (no index_train.csv in the set's folder) waits: it's listed at the end and
#    not counted as a failure; run the plan again once they're made.
# 4. The table (python -m baselines.collect).
# Runs at once: up to JOBS (default 4) in total, within the table's limit and apart lines (GPU memory): one
# ResNet-152 at a time and never next to a ResNet-50, up to 2 ResNet-50s, up to 4 MobileNets. Runs are independent
# (own seed, own folder), so the results are the same as one at a time. Within each seed the runs go model by model
# (the order of the limit lines); the models on the table's last line (ResNet-152) go after all the others, required
# rows then optional ones (it then runs one at a time, next to nothing). Whatever fits starts; a run that has to wait holds back later runs of its model
# and of the models kept apart from it, so it isn't skipped forever. A step that runs out of GPU memory anyway is
# retried once with nothing else running (then it counts as failed). WORKERS (image-loading processes per step)
# defaults to the cores / JOBS, between 2 and 8.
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
JOBS="${JOBS:-4}"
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

# The rows and the sets they train on: configs/baselines/experiments.yaml, read through python -m baselines.table
# --plan (python -m baselines.progress reads it too; python -m baselines.table alone prints a readable overview).
TABLE="${TABLE:-configs/baselines/experiments.yaml}"
PLAN_LINES=$("${PY[@]}" -m baselines.table --plan --table "$TABLE") || { echo "Couldn't read $TABLE"; exit 2; }
PRETRAINED=()   # "row model"
REQUIRED=()     # "row model mode extra-sets extra-damage", the sets as paths under the data root (seeds: SEEDS_<row>,
                # wave: WAVE_<row>)
OPTIONAL_ROWS=()
HAND_ROWS=()    # rows that train on the set the plan makes itself (made_by_plan: the hand-damaged copies)
HAND=""         # its path
HAND_SET=""     # its name
LIMIT_ORDER=()  # models with a limit line, in order: the order the runs go in within each seed
APART=()        # "model model" pairs never run together
LAST=()         # models run after every other run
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
while read -r kind a b c d e f g h _; do
    case "$kind" in
        set) printf -v "SET_$a" '%s' "$b"; [ "${c:-}" = made_by_plan ] && { HAND="$b"; HAND_SET="$a"; } ;;
        pretrained) PRETRAINED+=("$a $b") ;;
        limit) printf -v "LIMIT_$a" '%s' "$b"; LIMIT_ORDER+=("$a") ;;
        apart) APART+=("$a $b") ;;
        last) LAST+=("$a") ;;
        row)
            extra=$(set_paths "$d") || exit 2
            printf -v "SEEDS_$a" '%s' "${f//,/ }"
            printf -v "WAVE_$a" '%s' "$g"
            [ -n "$HAND_SET" ] && case ",$d," in *",$HAND_SET,"*) HAND_ROWS+=("$a") ;; esac
            if [ "${h:-}" = optional ]; then OPTIONAL_ROWS+=("$a $b $c $extra $e"); else REQUIRED+=("$a $b $c $extra $e"); fi ;;
        '') ;;
        *) echo "$TABLE: unknown line '$kind $a ...'"; exit 2 ;;
    esac
done <<< "$PLAN_LINES"
EXPERIMENTS=("${REQUIRED[@]}")
[ -n "${OPTIONAL:-}" ] && EXPERIMENTS+=(${OPTIONAL_ROWS[@]+"${OPTIONAL_ROWS[@]}"})

# For python -m baselines.progress: how this plan runs, and each step's state in status/<step>
# ("running <start>", "ok <start> <end>" or "fail <exit code> <start> <end>", start and end in seconds).
STATUS="$LOGS/status"
mkdir -p "$STATUS"
limits=""
for m in ${LIMIT_ORDER[@]+"${LIMIT_ORDER[@]}"}; do v="LIMIT_$m"; limits="${limits:+$limits,}$m:${!v}"; done
apart=""
for pair in ${APART[@]+"${APART[@]}"}; do apart="${apart:+$apart,}${pair/ /+}"; done
last=$(IFS=,; echo "${LAST[*]-}")
printf 'pid=%s\nstarted=%s\njobs=%s\nsteps=%s\noptional=%s\nlimits=%s\napart=%s\nlast=%s\n' "$$" "$(date +%s)" "$JOBS" \
    "$STEPS" "${OPTIONAL:-}" "$limits" "$apart" "$last" > "$LOGS/plan_state"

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
    elif [ -n "${OOM_RETRY:-}" ] && grep -qE "CUDA out of memory|OutOfMemoryError" "$log" 2>/dev/null; then
        rm -f "$STATUS/$name"   # queued again, as far as the progress board knows
        echo "[$(stamp)] OOM   $name: out of GPU memory; it runs again later with nothing else running"
        return 75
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
    # Returns 75 when a step ran out of GPU memory and OOM_RETRY is set: the scheduler runs it again alone.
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
    local rc=0
    if wants train; then
        step "train_$tag" "$run/summary.json" "${PY[@]}" -m baselines.train "${args[@]}" || return $?
        step "test_$tag" "$run/test_summary.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests "$TESTS" --workers "$WORKERS" || rc=$?
        [ "$rc" -eq 75 ] && return 75
    fi
    if wants manual && [ -f "$run/best.pt" ]; then
        step "manual_$tag" "$run/test_summary_manual.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual --tag manual --workers "$WORKERS" \
            || return $?
    fi
}

has_work() {  # row model extra seed: would model() start a step? (if not, it only prints SKIP / WAIT lines)
    local run="$RUNS/exp${1}_${2}_s${4}" tag="${1}_s${4}" force="${FORCE:-}"
    if wants train; then
        if selected "train_$tag" && { [ -n "$force" ] || [ ! -f "$run/summary.json" ]; }; then
            [ "$3" != "-" ] && [ ! -f "$run/summary.json" ] && [ -n "$(missing_sets "$3")" ] && return 1
            return 0
        fi
        selected "test_$tag" && { [ -n "$force" ] || [ ! -f "$run/test_summary.json" ]; } && return 0
    fi
    wants manual && [ -f "$run/best.pt" ] && selected "manual_$tag" &&
        { [ -n "$force" ] || [ ! -f "$run/test_summary_manual.json" ]; } && return 0
    return 1
}

# ---- the scheduler: which runs may share the GPU (the table's limit / apart lines, and JOBS in total)
R_PIDS=()    # the runs going now: their pid, model, whether alone (an out-of-memory retry), and queue item
R_MODELS=()
R_ALONE=()
R_ITEMS=()
limit_of() { local v="LIMIT_$1"; echo "${!v:-$JOBS}"; }
apart_from() {  # model: the models it's never run with, one per line
    local pair a b
    for pair in ${APART[@]+"${APART[@]}"}; do
        read -r a b <<< "$pair"
        [ "$a" = "$1" ] && echo "$b"
        [ "$b" = "$1" ] && echo "$a"
    done
}
fits() {  # model alone held-back: may a run of this model start now?
    local arch="$1" alone="$2" held="$3" n=${#R_PIDS[@]} same=0 i other
    [ "$alone" = 1 ] && { [ "$n" -eq 0 ]; return; }
    [ "$n" -ge "$JOBS" ] && return 1
    case "$held" in *" $arch "*) return 1 ;; esac
    for (( i = 0; i < n; i++ )); do
        [ "${R_ALONE[$i]}" = 1 ] && return 1
        [ "${R_MODELS[$i]}" = "$arch" ] && same=$(( same + 1 ))
        for other in $(apart_from "$arch"); do [ "${R_MODELS[$i]}" = "$other" ] && return 1; done
    done
    [ "$same" -lt "$(limit_of "$arch")" ]
}
reap() {  # drop the runs that have finished; one that ran out of GPU memory goes back to the front, alone
    local live i keep_p=() keep_m=() keep_a=() keep_i=() rc
    live=" $(jobs -rp | tr '\n' ' ') "
    for (( i = 0; i < ${#R_PIDS[@]}; i++ )); do
        case "$live" in
            *" ${R_PIDS[$i]} "*)
                keep_p+=("${R_PIDS[$i]}"); keep_m+=("${R_MODELS[$i]}"); keep_a+=("${R_ALONE[$i]}"); keep_i+=("${R_ITEMS[$i]}") ;;
            *)
                rc=0
                wait "${R_PIDS[$i]}" || rc=$?
                [ "$rc" -eq 75 ] && PENDING=("${R_ITEMS[$i]% *} 1" ${PENDING[@]+"${PENDING[@]}"})
                REAPED=1 ;;
        esac
    done
    R_PIDS=(${keep_p[@]+"${keep_p[@]}"}); R_MODELS=(${keep_m[@]+"${keep_m[@]}"})
    R_ALONE=(${keep_a[@]+"${keep_a[@]}"}); R_ITEMS=(${keep_i[@]+"${keep_i[@]}"})
}

rules=""
for m in ${LIMIT_ORDER[@]+"${LIMIT_ORDER[@]}"}; do rules="${rules:+$rules, }$m $(limit_of "$m")"; done
for pair in ${APART[@]+"${APART[@]}"}; do rules="${rules:+$rules; }${pair/ / never with }"; done
[ ${#LAST[@]} -gt 0 ] && rules="${rules:+$rules; }${LAST[*]} last"
seeds_of() { local v="SEEDS_$1"; echo "${!v}"; }
wave_of() { local v="WAVE_$1"; echo "${!v}"; }
n_runs=0
for e in "${EXPERIMENTS[@]}"; do read -r row _ <<< "$e"; for s in $(seeds_of "$row"); do n_runs=$(( n_runs + 1 )); done; done
echo "[$(stamp)] plan: STEPS=$STEPS, ${#EXPERIMENTS[@]} rows ($n_runs runs), up to $JOBS run(s) at a time${rules:+ ($rules)}," \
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
    for seed in $(seeds_of "$row"); do selected "train_${row}_s$seed" && need_hand=1; done
done
if wants train && [ -n "$need_hand" ]; then
    ONLY="" step export_hand "$DATA/$HAND" "${PY[@]}" -m baselines.export --modes mixed --roles train
fi

# Wave by wave; within a wave seed 0 of every row, then seed 1, then seed 2 (each row only its own seeds); the
# optional rows after all of those. Within a seed, model by model in the order of the table's limit lines (models
# without one last), rows in table order. All of that first for every model but the table's last ones, then again
# for those. A queue item is "row model mode extra extra-mode seed alone" (alone = 1: an out-of-memory retry, run
# with nothing else).
by_model() {  # rows...: the same rows, grouped by model
    local m e row arch seen=" "
    for m in ${LIMIT_ORDER[@]+"${LIMIT_ORDER[@]}"}; do
        for e in "$@"; do read -r row arch _ <<< "$e"; [ "$arch" = "$m" ] && echo "$e"; done
        seen="$seen$m "
    done
    for e in "$@"; do
        read -r row arch _ <<< "$e"
        case "$seen" in *" $arch "*) ;; *) echo "$e" ;; esac
    done
}
is_last() { case " ${LAST[*]-} " in *" $1 "*) return 0 ;; esac; return 1; }
PENDING=()
add_runs() {  # first|last rows...: queue the rows' runs of the models that go first (or last)
    local part="$1" wave seed e row arch waves seeds
    shift
    waves=$(for e in "$@"; do read -r row _ <<< "$e"; wave_of "$row"; done | sort -n -u)
    for wave in $waves; do
        seeds=$(for e in "$@"; do
            read -r row _ <<< "$e"; [ "$(wave_of "$row")" = "$wave" ] && seeds_of "$row" | tr ' ' '\n'
        done | sort -n -u)
        for seed in $seeds; do
            while read -r e; do
                [ -n "$e" ] || continue
                read -r row arch _ <<< "$e"
                [ "$(wave_of "$row")" = "$wave" ] || continue
                case " $(seeds_of "$row") " in *" $seed "*) ;; *) continue ;; esac
                if is_last "$arch"; then [ "$part" = last ] || continue; else [ "$part" = first ] || continue; fi
                PENDING+=("$e $seed 0")
            done < <(by_model "$@")
        done
    done
}
for part in first last; do
    add_runs "$part" "${REQUIRED[@]}"
    [ -n "${OPTIONAL:-}" ] && add_runs "$part" ${OPTIONAL_ROWS[@]+"${OPTIONAL_ROWS[@]}"}
done

# Each pass starts every queued run that fits, in queue order. A run that has to wait holds back the later runs of
# its model and of the models kept apart from it (an alone retry holds back everything), so a ResNet-152 waiting
# for ResNet-50s to finish gets its turn before the next ResNet-50 starts.
while [ ${#PENDING[@]} -gt 0 ] || [ ${#R_PIDS[@]} -gt 0 ]; do
    REAPED=""
    reap
    STARTED=""
    held=" "      # models held back by an earlier waiting run
    frozen=""     # an alone retry is waiting for the GPU to empty: nothing after it starts
    rest=()
    for item in ${PENDING[@]+"${PENDING[@]}"}; do
        # shellcheck disable=SC2086
        set -- $item
        row="$1" arch="$2" extra="$4" seed="$6" alone="$7"
        if ! has_work "$row" "$arch" "$extra" "$seed"; then
            model "$1" "$2" "$3" "$4" "$5" "$6"   # only SKIP / WAIT lines
        elif [ -z "$frozen" ] && fits "$arch" "$alone" "$held"; then
            retry=1
            [ "$alone" = 1 ] && retry=""
            ( OOM_RETRY="$retry" model "$1" "$2" "$3" "$4" "$5" "$6" ) &
            R_PIDS+=("$!"); R_MODELS+=("$arch"); R_ALONE+=("$alone"); R_ITEMS+=("$item")
            STARTED=1
        else
            rest+=("$item")
            [ "$alone" = 1 ] && frozen=1
            held="$held$arch $(apart_from "$arch" | tr '\n' ' ')"
        fi
    done
    PENDING=(${rest[@]+"${rest[@]}"})
    [ -z "$STARTED" ] && [ -z "$REAPED" ] && sleep 0.5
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
