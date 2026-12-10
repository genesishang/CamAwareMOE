#!/usr/bin/env bash
# The experiment table (EXPERIMENT_CHOICES.md 12, the MoE's rows 13). Each step logs to <data root>/runs/baselines/logs/<name>.log; if a step fails the next one still runs; the
# table is rebuilt at the end. Needs the index: uv run python -m baselines.index (once). The remote UI's
# Experiments → Tiny ImageNet baselines → Run the plan starts it in tmux (scripts/remote_baselines.sh).
#
#     nohup scripts/baselines_plan.sh > baselines_plan.log 2>&1 &
#     JOBS=1 scripts/baselines_plan.sh            # one run at a time (default: up to 4, see below)
#     OPTIONAL=1 scripts/baselines_plan.sh        # also the optional rows 10 and 13
#     ONLY=3a scripts/baselines_plan.sh           # only the steps whose name contains "3a"
#     ONLY=_s0 scripts/baselines_plan.sh          # one seed per row
#     ONLY=blv_d_s1,unseen_d_s0 scripts/baselines_plan.sh   # several: the steps whose name contains any of them
#     STEPS=train scripts/baselines_plan.sh       # skip the ES-test manual tests (54,000 photos each)
#     STEPS=manual scripts/baselines_plan.sh      # only the ES-test manual tests
#
# 1. Row 1, pretrained only (1a ResNet-50, 1b ResNet-152, 1c MobileNetV3): ES-test auto (10,000) + VizWiz (2,397) +
#    ES-tune (and ES-test manual).
# 2. Row 5's hand-damaged copies of the 90k Tiny training photos (baselines.export --modes mixed: the same damage
#    as training), once.
#    And the BLV flaw rates (python -m baselines.es_flaws -> ES_RATES, default configs/baselines/es_blv_rates.json)
#    when a row with BLV flaws on the ES photos (row blv) will train and they aren't there yet.
#    And the teacher-labelled VizWiz QA photos (python -m baselines.vizwiz_qa -> <index>/vizwiz_qa.csv) when row vizqa
#    will train and they aren't there yet.
# 3. Every trained row, in the table's order (configs/baselines/experiments.yaml; optional rows in their place with
#    OPTIONAL=1), each run's seeds one after another: 2a s0, s1, s2, then 2b, ... ResNet-152 runs go after every other
#    run (the table's gpu: last). Each run: train, test (ES-test auto + VizWiz), then ES-test manual (test_summary_manual.json).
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
#      2d-5d  the MoE (EXPERIMENT_CHOICES.md 13) on 2-5's data; also ES-test manual with the router reading the real
#             settings (test_summary_manual_settings.json: an upper bound, never a result)
#    Wave 2, clean mode (no damage on Tiny), seeds 0-2 (the MoE too; only row 23's tuning grid seed 0):
#      14a-c  real only                                                 ResNet-50 / ResNet-152 / MobileNetV3
#      15a-c  + the GAN set
#      16a-c  + the diffusion set
#      19a-c  + the same 90k Tiny photos again, clean (a check: should match 14)
#      20a-c  + row 5's 90k hand-damaged copies
#      14d-16d  the MoE on 14-16's data
#      20d    the MoE on 20's data
#      blv_*  clean Tiny, BLV flaws on the ES training photos: ResNet-50 / MoE / MoE + flaw teacher
#      vizqa_a, vizqa_c  ResNet-50 / MobileNetV3 on the VizWiz QA photos alone, teacher-labelled (EXPERIMENT_CHOICES.md 18)
#      unseen_d, unseen_t  blv_d / blv_t without the 55 VizWiz classes (ES-test on the other 145 only, no VizWiz
#             test); their routing on the 55: baselines.expert_check --classes 55 --vizwiz (EXPERIMENT_CHOICES.md 16)
#      hard_t  blv_t with hard routing: each ES photo only to its flaws' experts in training (EXPERIMENT_CHOICES.md 19)
#      cfix_*  20d against expert collapse, seed 0: warm-up / balance + importance / router noise / shared head /
#             capacity, and all of them at once (EXPERIMENT_CHOICES.md 20; ONLY=cfix)
#    The presentation set (the table's first: 2d / 3d / 4d / 5d seed by seed, then 8 and 9a seed 0; EXPERIMENT_CHOICES.md
#    13.10) goes before all of the above and below; its ES-test manual tests come right after it.
#    Wave 3, the MoE's ablations, 3 seeds, on the data of the best of 2d / 3d / 4d (mean ES-tune auto): once every
#    seed of those is done, python -m baselines.pick_best picks it and writes why (runs/baselines/moe_pick.json, and
#    moe_pick.md to paste into EXPERIMENT_CHOICES.md 13.8); until then they wait (and are listed at the end).
#      8      fixed equal gates, no settings
#      9a-c   no settings / settings dropout without KL / + hand flaw labels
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
# ResNet-152 at a time and never next to a ResNet-50 or an MoE, up to 2 ResNet-50s, 2 MoEs, up to 4 MobileNets. Runs are independent
# (own seed, own folder), so the results are the same as one at a time. The runs go in the table's order; the models
# on the table's last line (ResNet-152) go after all the others, in the table's order too (it then runs one at a
# time, next to nothing). Whatever fits starts; a run that has to wait holds back later runs of its model
# and of the models kept apart from it, so it isn't skipped forever. A step that runs out of GPU memory anyway is
# retried once with nothing else running (then it counts as failed). WORKERS (image-loading processes per step)
# defaults to the cores / JOBS, between 2 and 8; a WORKERS set by hand (WORKERS=9 ..., or the remote UI's "Workers
# per run") is used as given, above the cores if asked.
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
if [ -n "${WORKERS:-}" ]; then   # set by hand (or the remote UI): used as given
    case "$WORKERS" in *[!0-9]*|0) echo "WORKERS must be a whole number from 1 up, not '$WORKERS'"; exit 2 ;; esac
else
    WORKERS=$(( CORES / JOBS ))
    [ "$WORKERS" -gt 8 ] && WORKERS=8
    [ "$WORKERS" -lt 2 ] && WORKERS=2
fi
TESTS="es_test_auto,vizwiz"
AWAKE=()
command -v caffeinate > /dev/null && AWAKE=(caffeinate -i -s)
# Failed and waiting steps, one per line: files, because parallel models run in subshells.
FAILED="$LOGS/.failed.$$"
WAITING="$LOGS/.waiting.$$"
WAIT_PICK="$LOGS/.wait_pick.$$"
: > "$FAILED"
: > "$WAITING"
: > "$WAIT_PICK"
trap 'rm -f "$FAILED" "$WAITING" "$WAIT_PICK"' EXIT

# The rows and the sets they train on: configs/baselines/experiments.yaml, read through python -m baselines.table
# --plan (python -m baselines.progress reads it too; python -m baselines.table alone prints a readable overview).
TABLE="${TABLE:-configs/baselines/experiments.yaml}"
PLAN_LINES=$("${PY[@]}" -m baselines.table --plan --table "$TABLE") || { echo "Couldn't read $TABLE"; exit 2; }
PRETRAINED=()   # "row model"
REQUIRED=()     # "row model mode extra-sets extra-damage train-options", the sets as paths under the data root (seeds:
                # SEEDS_<row>, wave: WAVE_<row>); a data_from row has @pick fields until baselines.pick_best fills them
OPTIONAL_ROWS=()
HAND_ROWS=()    # rows that train on the set the plan makes itself (made_by_plan: the hand-damaged copies)
HAND=""         # its path
HAND_SET=""     # its name
BLV_ROWS=()     # rows with BLV flaws on the ES photos (--es-flaws blv): they need the flaw rates (ES_RATES)
ES_RATES="${ES_RATES:-configs/baselines/es_blv_rates.json}"
VIZQA_ROWS=()   # rows trained on the VizWiz QA photos alone (--train-data=vizqa): they need vizwiz_qa.csv
LIMIT_ORDER=()  # models with a limit line
APART=()        # "model model" pairs never run together
LAST=()         # models run after every other run
FIRST=()        # "row seed": the presentation set (EXPERIMENT_CHOICES.md 13.10), run before everything else
EXPERIMENTS=()  # the rows this plan runs (REQUIRED, and OPTIONAL_ROWS with OPTIONAL=1), in the table's order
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
while read -r kind a b c d e f g h i _; do
    case "$kind" in
        set) printf -v "SET_$a" '%s' "$b"; [ "${c:-}" = made_by_plan ] && { HAND="$b"; HAND_SET="$a"; } ;;
        pretrained) PRETRAINED+=("$a $b") ;;
        limit) printf -v "LIMIT_$a" '%s' "$b"; LIMIT_ORDER+=("$a") ;;
        apart) APART+=("$a $b") ;;
        last) LAST+=("$a") ;;
        first) FIRST+=("$a $b") ;;
        row)
            case "$d" in @pick:*) extra="$d" ;; *) extra=$(set_paths "$d") || exit 2 ;; esac
            printf -v "SEEDS_$a" '%s' "${f//,/ }"
            printf -v "WAVE_$a" '%s' "$g"
            [ -n "$HAND_SET" ] && case ",$d," in *",$HAND_SET,"*) HAND_ROWS+=("$a") ;; esac
            case ",$h," in *",--es-flaws=blv,"*) BLV_ROWS+=("$a") ;; esac
            case ",$h," in *",--train-data=vizqa,"*) VIZQA_ROWS+=("$a") ;; esac
            if [ "${i:-}" = optional ]; then OPTIONAL_ROWS+=("$a $b $c $extra $e $h"); else REQUIRED+=("$a $b $c $extra $e $h"); fi
            [ "${i:-}" = optional ] && [ -z "${OPTIONAL:-}" ] || EXPERIMENTS+=("$a $b $c $extra $e $h") ;;
        '') ;;
        *) echo "$TABLE: unknown line '$kind $a ...'"; exit 2 ;;
    esac
done <<< "$PLAN_LINES"

# For python -m baselines.progress: how this plan runs, and each step's state in status/<step>
# ("running <start>", "ok <start> <end>" or "fail <exit code> <start> <end>", start and end in seconds).
STATUS="$LOGS/status"
mkdir -p "$STATUS"
limits=""
for m in ${LIMIT_ORDER[@]+"${LIMIT_ORDER[@]}"}; do v="LIMIT_$m"; limits="${limits:+$limits,}$m:${!v}"; done
apart=""
for pair in ${APART[@]+"${APART[@]}"}; do apart="${apart:+$apart,}${pair/ /+}"; done
last=$(IFS=,; echo "${LAST[*]-}")
printf 'pid=%s\nstarted=%s\njobs=%s\nsteps=%s\noptional=%s\nlimits=%s\napart=%s\nlast=%s\nonly=%s\n' "$$" "$(date +%s)" \
    "$JOBS" "$STEPS" "${OPTIONAL:-}" "$limits" "$apart" "$last" "${ONLY:-}" > "$LOGS/plan_state"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
wants() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }
selected() {  # step name: does ONLY pick it? (empty: every step; a,b,c: a step whose name contains any of them)
    [ -z "${ONLY:-}" ] && return 0
    local o picks
    IFS=, read -r -a picks <<< "$ONLY"
    for o in ${picks[@]+"${picks[@]}"}; do
        [ -n "$o" ] && case "$1" in *"$o"*) return 0 ;; esac
    done
    return 1
}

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

upper_bound() {  # model train-options: does the run get the settings upper bound (an MoE whose router reads them,
    # or ResNet-50 + FiLM)?
    [ "$1" = resnet50_film ] && return 0
    [ "$1" = moe ] || return 1
    case ",$2," in *",--moe-gates=fixed,"*|*",--moe-settings=none,"*) return 1 ;; esac
    return 0
}

model() {  # row model mode extra extra-mode train-options seed [part]: everything for one run, in order (a failed
    # training skips its tests). part: all (default), train (training and its test only) or manual (the ES-test manual
    # tests only: the presentation set's, run after all of it). Returns 75 when a step ran out of GPU memory and
    # OOM_RETRY is set: the scheduler runs it again alone.
    local row="$1" arch="$2" mode="$3" extra="$4" extra_mode="$5" opts="$6" seed="$7" part="${8:-all}"
    local run="$RUNS/exp${row}_${arch}_s${seed}" tag="${row}_s${seed}"
    local args=(--experiment "$row" --model "$arch" --mode "$mode" --seed "$seed" --workers "$WORKERS")
    if [ "$opts" != "-" ]; then
        IFS=, read -r -a more <<< "$opts"
        args+=("${more[@]}")
    fi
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
    local rc=0 tests="$TESTS"
    # trained without the 55 VizWiz classes (row unseen): no VizWiz test (baselines.test refuses it), ES only
    case ",$opts," in *",--classes=no_vizwiz,"*) tests=$(echo ",$TESTS," | sed 's/,vizwiz[^,]*//g; s/^,//; s/,$//') ;; esac
    if wants train && [ "$part" != manual ]; then
        step "train_$tag" "$run/summary.json" "${PY[@]}" -m baselines.train "${args[@]}" || return $?
        step "test_$tag" "$run/test_summary.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests "$tests" --workers "$WORKERS" || rc=$?
        [ "$rc" -eq 75 ] && return 75
    fi
    if wants manual && [ "$part" != train ] && [ -f "$run/best.pt" ]; then
        step "manual_$tag" "$run/test_summary_manual.json" \
            "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual --tag manual --workers "$WORKERS" \
            || return $?
        if upper_bound "$arch" "$opts"; then
            step "upper_$tag" "$run/test_summary_manual_settings.json" \
                "${PY[@]}" -m baselines.test --checkpoint "$run/best.pt" --tests es_test_manual_settings \
                --tag manual_settings --workers "$WORKERS" || return $?
        fi
    fi
}

has_work() {  # row model extra seed train-options [part]: would model() start a step? (if not, it only prints SKIP /
    # WAIT lines)
    local run="$RUNS/exp${1}_${2}_s${4}" tag="${1}_s${4}" force="${FORCE:-}" part="${6:-all}"
    if wants train && [ "$part" != manual ]; then
        if selected "train_$tag" && { [ -n "$force" ] || [ ! -f "$run/summary.json" ]; }; then
            [ "$3" != "-" ] && [ ! -f "$run/summary.json" ] && [ -n "$(missing_sets "$3")" ] && return 1
            return 0
        fi
        selected "test_$tag" && { [ -n "$force" ] || [ ! -f "$run/test_summary.json" ]; } && return 0
    fi
    [ "$part" = train ] && return 1
    wants manual && [ -f "$run/best.pt" ] && selected "manual_$tag" &&
        { [ -n "$force" ] || [ ! -f "$run/test_summary_manual.json" ]; } && return 0
    wants manual && [ -f "$run/best.pt" ] && upper_bound "$2" "$5" && selected "upper_$tag" &&
        { [ -n "$force" ] || [ ! -f "$run/test_summary_manual_settings.json" ]; } && return 0
    return 1
}

# ---- rows 8 / 9 (data_from): their data is the best of other rows', picked once those are all finished
PICKED=()   # "candidates mode extra-paths extra-mode picked-row", or "candidates -" when there's no pick
picked_data() {  # candidates (a+b+c): sets PICK to "mode extra-paths extra-mode row", or to "" if there's no pick
    local entry line rc=0 mode sets emode row paths
    PICK=""
    for entry in ${PICKED[@]+"${PICKED[@]}"}; do
        case "$entry" in "$1 "*) PICK="${entry#"$1 "}"; [ "$PICK" = "-" ] && PICK=""; return ;; esac
    done
    line=$("${PY[@]}" -m baselines.pick_best --from "${1//+/,}" --runs "$RUNS" --table "$TABLE" --plan 2>> "$LOGS/pick_moe.log" | tail -1) || rc=$?
    if [ "$rc" -ne 0 ] || [ -z "$line" ]; then
        PICKED+=("$1 -")
        echo "[$(stamp)] NO PICK of ${1//+/, } yet: not all finished (see $LOGS/pick_moe.log)"
        return
    fi
    read -r mode sets emode row <<< "$line"
    paths=$(set_paths "$sets") || exit 2
    PICK="$mode $paths $emode $row"
    PICKED+=("$1 $PICK")
    echo "[$(stamp)] PICK  $row's data for the rows that take the best of ${1//+/, } ($RUNS/moe_pick.json says why)"
}
training_ahead() {  # row seed: is that run's training still queued or running? (its deferred manual tests wait)
    local item f
    for item in ${PENDING[@]+"${PENDING[@]}"} ${R_ITEMS[@]+"${R_ITEMS[@]}"}; do
        read -r -a f <<< "$item"
        [ "${f[0]}" = "$1" ] && [ "${f[6]}" = "$2" ] && [ "${f[7]}" != manual ] && return 0
    done
    return 1
}
waits_for() {  # candidates (a+b+c): is a run of one of them still queued or running?
    local item row
    for item in ${PENDING[@]+"${PENDING[@]}"} ${R_ITEMS[@]+"${R_ITEMS[@]}"}; do
        read -r row _ <<< "$item"
        case "+$1+" in *"+$row+"*) return 0 ;; esac
    done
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
# The BLV flaw rates (baselines.es_flaws: counted on the VizWiz fit split), once, before a row that needs them trains.
need_rates=""
for row in ${BLV_ROWS[@]+"${BLV_ROWS[@]}"}; do
    for seed in $(seeds_of "$row"); do selected "train_${row}_s$seed" && need_rates=1; done
done
if wants train && [ -n "$need_rates" ]; then
    ONLY="" step es_rates "$ES_RATES" "${PY[@]}" -m baselines.es_flaws --out "$ES_RATES"
fi
# The VizWiz QA photos and their teacher labels (baselines.vizwiz_qa), once, before row vizqa trains.
need_vizqa=""
for row in ${VIZQA_ROWS[@]+"${VIZQA_ROWS[@]}"}; do
    for seed in $(seeds_of "$row"); do selected "train_${row}_s$seed" && need_vizqa=1; done
done
if wants train && [ -n "$need_vizqa" ]; then
    ONLY="" step vizqa_labels "$DATA/baselines/index/vizwiz_qa.csv" "${PY[@]}" -m baselines.vizwiz_qa \
        --workers "$WORKERS"
fi

# Wave by wave; within a wave seed 0 of every row, then seed 1, then seed 2 (each row only its own seeds); the
# optional rows after all of those. Within a seed, model by model in the order of the table's limit lines (models
# without one last), rows in table order. All of that first for every model but the table's last ones, then again
# for those. The presentation set (the table's first lines) goes before all of it: its training and tests, then its
# ES-test manual tests. A queue item is "row model mode extra extra-mode train-options seed part alone" (part: all,
# train or manual, see model(); alone = 1: an out-of-memory retry, run with nothing else).
is_last() { case " ${LAST[*]-} " in *" $1 "*) return 0 ;; esac; return 1; }
PENDING=()
add_runs() {  # first|last rows...: queue the rows' runs of the models that go first (or last), in the rows' order (the
    # table's), each run's seeds one after another
    local part="$1" seed e row arch
    shift
    for e in "$@"; do
        read -r row arch _ <<< "$e"
        if is_last "$arch"; then [ "$part" = last ] || continue; else [ "$part" = first ] || continue; fi
        for seed in $(seeds_of "$row"); do
            in_first "$row" "$seed" && continue   # queued already, at the front
            PENDING+=("$e $seed all 0")
        done
    done
}
in_first() {  # row seed: is it in the presentation set?
    local fs
    for fs in ${FIRST[@]+"${FIRST[@]}"}; do [ "$fs" = "$1 $2" ] && return 0; done
    return 1
}
row_entry() {  # row: its "row model mode extra extra-mode train-options" among the rows this plan runs
    local e r
    for e in "${EXPERIMENTS[@]}"; do read -r r _ <<< "$e"; [ "$r" = "$1" ] && { echo "$e"; return; }; done
}
# The presentation set first (training and test), then its ES-test manual tests, then everything else.
for part in train manual; do
    for fs in ${FIRST[@]+"${FIRST[@]}"}; do
        read -r frow fseed <<< "$fs"
        e=$(row_entry "$frow")
        [ -n "$e" ] && PENDING+=("$e $fseed $part 0")
    done
done
for part in first last; do
    add_runs "$part" "${EXPERIMENTS[@]}"
done

# Each pass starts every queued run that fits, in queue order. A run that has to wait holds back the later runs of
# its model and of the models kept apart from it (an alone retry holds back everything), so a ResNet-152 waiting
# for ResNet-50s to finish gets its turn before the next ResNet-50 starts.
while [ ${#PENDING[@]} -gt 0 ] || [ ${#R_PIDS[@]} -gt 0 ]; do
    REAPED=""
    reap
    STARTED=""
    held=" "      # models held back by an earlier waiting run
    pick_held=" " # models whose slots are kept for a run waiting for its pick (its manual tests may still go)
    frozen=""     # an alone retry is waiting for the GPU to empty: nothing after it starts
    rest=()
    for item in ${PENDING[@]+"${PENDING[@]}"}; do
        # shellcheck disable=SC2086
        set -- $item
        if [ "${4#@pick:}" != "$4" ]; then   # a data_from row: wait for its candidates, then take the pick's data
            cands="${4#@pick:}"
            sel=""
            for kind in train test manual upper; do selected "${kind}_${1}_s$7" && sel=1; done
            [ -n "$sel" ] || continue   # ONLY leaves this run out
            if waits_for "$cands"; then rest+=("$item"); pick_held="$pick_held$2 "; continue; fi
            picked_data "$cands"
            if [ -z "$PICK" ]; then
                echo "[$(stamp)] WAIT  train_${1}_s$7: no pick of ${cands//+/, } yet (they aren't all finished)"
                echo "train_${1}_s$7" >> "$WAIT_PICK"
                continue
            fi
            read -r pmode ppaths pemode prow <<< "$PICK"
            popts="--data-from=$prow"
            [ "$6" != "-" ] && popts="$6,$popts"
            item="$1 $2 $pmode $ppaths $pemode $popts $7 $8 $9"
            # shellcheck disable=SC2086
            set -- $item
        fi
        row="$1" arch="$2" extra="$4" opts="$6" seed="$7" part="$8" alone="$9"
        if [ "$part" = manual ] && training_ahead "$row" "$seed"; then
            rest+=("$item")   # the presentation set's manual tests: once that run has trained
        elif ! has_work "$row" "$arch" "$extra" "$seed" "$opts" "$part"; then
            model "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8"   # only SKIP / WAIT lines
        elif [ "$part" != manual ] && case "$pick_held" in *" $arch "*) true ;; *) false ;; esac; then
            rest+=("$item")   # a slot kept for a presentation run waiting for its pick
        elif [ -z "$frozen" ] && fits "$arch" "$alone" "$held"; then
            retry=1
            [ "$alone" = 1 ] && retry=""
            ( OOM_RETRY="$retry" model "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" ) &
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
wait_pick=$(tr '\n' ' ' < "$WAIT_PICK")
[ -n "$waiting" ] && echo "[$(stamp)] Waiting for their sets (run the plan again once they're made): $waiting"
[ -n "$wait_pick" ] && echo "[$(stamp)] Waiting for the pick of their data (run the plan again once every seed of" \
    "the rows they pick from is done): $wait_pick"
if [ -z "$failed" ]; then
    echo "[$(stamp)] ALL DONE, no failures. Table: $RUNS/baseline_results.md"
else
    echo "[$(stamp)] ALL DONE, failed: $failed"
    exit 1
fi
