"""Progress of the experiment-table plan (scripts/baselines_plan.sh): a bar per run, and an ETA.

    python -m baselines.progress            # once
    python -m baselines.progress --watch    # redraw every 30 s (Ctrl+C to stop); remote_baselines.sh shows it
                                            # above the plan in its tmux window

Reads the rows from configs/baselines/experiments.yaml (via baselines.table: the plan's own list) and, under
<data root>/runs/baselines/:
    logs/plan_state      how the plan runs (its pid, how many models at a time, which steps, optional rows, ONLY)
    logs/status/<step>   each step's state: running / ok / fail, with start and end times
    logs/<step>.log      a running training's epoch and step (its progress)
    exp<row>_<model>_s<seed>/, pretrained_only*/   the done-files (summary.json, test_summary*.json)
A run is done once its wanted steps' done-files are there, so runs finished before the board existed count too.

The ETA adds up what's left: a running training from its own speed so far; a queued step from the average time
that kind of step (train / test / manual) took for that model in this plan, or a rough guess until one has
finished (then the ETA is marked ~?). It allows for how many run at once: JOBS in total, the table's limit per model
(one ResNet-152 at a time, ...), its apart pairs (models that never run together) and its last models (run after all
the others). Rows waiting for their GAN or diffusion sets aren't in it. Each row shows only its own seeds.
The MoE's ablations (rows 8, 9a-c) wait for the pick of their data (python -m baselines.pick_best, once 2d / 3d / 4d are
done); the board says which data was picked and why (runs/baselines/moe_pick.json). An MoE whose router reads settings
has one more step, upper (ES-test manual with the real settings: the upper bound).
Rows of the presentation set (the table's first:, EXPERIMENT_CHOICES.md 13.10) are marked *, with their own count and
ETA in the header: the plan runs them before everything else.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from camawaremoe.utils.paths import data_root

from .common import runs_dir, set_name
from .table import TABLE, Row, read_first, read_last, read_rules, read_table  # noqa: F401  (Row: for callers)

# Rough minutes per step on the 5090, until a step of that kind and model has finished in this plan.
GUESS_MIN = {
    "train": {"mobilenet_v3": 40, "resnet50": 70, "resnet152": 150, "moe": 130, "resnet50_film": 90},
    "test": {"mobilenet_v3": 4, "resnet50": 5, "resnet152": 8, "moe": 6, "resnet50_film": 5},
    "manual": {"mobilenet_v3": 15, "resnet50": 20, "resnet152": 35, "moe": 25, "resnet50_film": 20},
}
STEP_LINE = re.compile(r"epoch (\d+) step (\d+)/(\d+)")


def rules_from_state(state, table=TABLE):
    """The rules the running plan wrote to plan_state (limits=a:1,b:2, apart=a+b, last=a), else the table's:
    (limits, apart, last)."""
    if "limits" not in state:
        return (*read_rules(table), read_last(table))
    limits = {m: int(n) for m, n in (x.split(":") for x in state["limits"].split(",") if x)}
    return (limits, [tuple(x.split("+")) for x in state.get("apart", "").split(",") if x],
            [x for x in state.get("last", "").split(",") if x])


def eta_seconds(runs, jobs, limits, apart, last=()):
    """Time left for the runs still to go, at most `jobs` at once and within each model's limit and the apart pairs;
    the last models' runs only start once the others are done."""
    if last:
        first = [r for r in runs if r.row.model not in last]
        later = [r for r in runs if r.row.model in last]
        return eta_seconds(first, jobs, limits, apart) + eta_seconds(later, jobs, limits, apart)
    left = {}
    for r in runs:
        if r.state in ("running", "queued", "failed"):
            left[r.row.model] = left.get(r.row.model, 0.0) + r.left
    if not left:
        return 0.0

    def cap(model):
        return max(1, min(limits.get(model, jobs), jobs))

    eta = sum(left.values()) / jobs
    for model, secs in left.items():
        eta = max(eta, secs / cap(model))
    for a, b in apart:
        eta = max(eta, left.get(a, 0.0) / cap(a) + left.get(b, 0.0) / cap(b))
    return eta


def read_state(logs):
    """logs/plan_state as a dict (empty if the plan never ran), plus alive: is that plan still running."""
    state = {}
    try:
        for line in (logs / "plan_state").read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                state[k] = v
    except FileNotFoundError:
        return {"alive": False}
    state["alive"] = pid_alive(state.get("pid"))
    return state


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
    except (TypeError, ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def read_status(logs, name):
    """logs/status/<name> as (state, start, end, exit code): state running / ok / fail, or None."""
    try:
        words = (logs / "status" / name).read_text().split()
    except FileNotFoundError:
        return None
    if words[0] == "running":
        return "running", float(words[1]), None, None
    if words[0] == "ok":
        return "ok", float(words[1]), float(words[2]), 0
    if words[0] == "fail":
        return "fail", float(words[2]), float(words[3]), int(words[1])
    return None


def set_ready(data, path):
    p = data / path
    return p.exists() if path.endswith(".csv") else (p / "index_train.csv").exists()


@dataclass
class Step:
    name: str
    kind: str         # train / test / manual
    done_file: Path
    log: Path


@dataclass
class Run:
    row: Row
    seed: int | None
    folder: Path
    steps: list
    state: str = "queued"   # done / running / failed / waiting / queued / skipped (left out by the plan's ONLY)
    frac: float = 0.0       # 0-1, by time
    left: float = 0.0       # seconds still to go
    guessed: bool = False   # left uses a rough guess
    detail: str = ""
    score: float | None = None
    first: bool = False     # in the presentation set


def run_folder(runs, row, seed):
    if row.pretrained:
        return runs / ("pretrained_only" if row.model == "mobilenet_v3" else f"pretrained_only_{row.model}")
    return runs / f"exp{row.row}_{row.model}_s{seed}"


def has_upper_bound(row):
    """An MoE whose router reads camera settings, or ResNet-50 + FiLM, also gets ES-test manual with them (the plan's
    upper_ step)."""
    if row.model == "resnet50_film":
        return True
    return row.model == "moe" and row.moe.get("gates") != "fixed" and row.moe.get("settings") != "none"


def make_runs(rows, runs, logs, wanted):
    out = []
    for row in rows:
        for seed in ([None] if row.pretrained else row.seeds):
            folder = run_folder(runs, row, seed)
            tag = row.row if row.pretrained else f"{row.row}_s{seed}"
            steps = []
            if "train" in wanted:
                if not row.pretrained:
                    steps.append(Step(f"train_{tag}", "train", folder / "summary.json", logs / f"train_{tag}.log"))
                steps.append(Step(f"test_{tag}", "test", folder / "test_summary.json", logs / f"test_{tag}.log"))
            if "manual" in wanted:
                steps.append(Step(f"manual_{tag}", "manual", folder / "test_summary_manual.json",
                                  logs / f"manual_{tag}.log"))
                if has_upper_bound(row):
                    steps.append(Step(f"upper_{tag}", "manual", folder / "test_summary_manual_settings.json",
                                      logs / f"upper_{tag}.log"))
            out.append(Run(row, seed, folder, steps))
    return out


def typical_times(runs, logs):
    """{(kind, model): mean seconds} over the steps that finished in this plan."""
    times = {}
    for run in runs:
        for st in run.steps:
            s = read_status(logs, st.name)
            if s and s[0] == "ok" and s[2] > s[1]:
                times.setdefault((st.kind, run.row.model), []).append(s[2] - s[1])
    return {k: sum(v) / len(v) for k, v in times.items()}


def train_progress(log, folder):
    """(fraction done, 'ep 3/5') from a running training's log, or (None, '')."""
    try:
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 20000))
            tail = f.read().decode(errors="replace")
    except FileNotFoundError:
        return None, ""
    found = STEP_LINE.findall(tail)
    if not found:
        return 0.0, "starting"
    epoch, step, n = (int(x) for x in found[-1])
    epochs = 5
    try:
        epochs = int(json.loads((folder / "config.json").read_text()).get("epochs", 5))
    except (FileNotFoundError, ValueError):
        pass
    return min(1.0, ((epoch - 1) * n + step) / (epochs * n)), f"ep {epoch}/{epochs}"


def only_picks(only, name):
    """The plan's ONLY (empty: every step; a,b,c: a step whose name contains any of them), as selected() there."""
    picks = [o for o in (only or "").split(",") if o]
    return not picks or any(o in name for o in picks)


def assess(run, logs, data, typical, alive, now, pick=None, only=""):
    """Fill in a run's state, fraction, time left and detail. only: the running plan's ONLY; a run it leaves out (no
    step of it picked) is "skipped" (not in this run) unless it is done."""
    total = done_t = left = 0.0
    running = failed = None
    for st in run.steps:
        est = typical.get((st.kind, run.row.model))
        if est is None:
            est, run.guessed = GUESS_MIN[st.kind][run.row.model] * 60, run.guessed or not st.done_file.exists()
        total += est
        status = read_status(logs, st.name)
        if st.done_file.exists():
            done_t += est
        elif status and status[0] == "running" and alive:
            running = st
            elapsed = now - status[1]
            frac = None
            if st.kind == "train":
                frac, run.detail = train_progress(st.log, run.folder)
            if frac and frac > 0.02:
                # its own speed so far, blended with the typical time over the first 10% (start-up is slow)
                w = min(1.0, frac / 0.1)
                step_left = w * elapsed * (1 - frac) / frac + (1 - w) * max(est - elapsed, 0.05 * est)
            else:
                frac = min(0.95, elapsed / est)
                step_left = max(est - elapsed, 0.05 * est)
            done_t += est * frac
            left += step_left
            if st.kind != "train":
                run.detail = st.kind
        else:
            if status and status[0] == "fail":
                failed = st
            left += est
    run.frac = done_t / total if total else 1.0
    if all(st.done_file.exists() for st in run.steps):
        run.state, run.left, run.frac = "done", 0.0, 1.0
        try:
            run.score = json.loads((run.folder / "test_summary.json").read_text())["es_test_auto"]["overall"]
        except (FileNotFoundError, KeyError, ValueError):
            pass
        return
    run.left = left
    if running:
        run.state = "running"
    elif alive and not any(only_picks(only, st.name) for st in run.steps if not st.done_file.exists()):
        run.state, run.left = "skipped", 0.0
    elif failed:
        run.state, run.detail = "failed", failed.name
    elif run.row.pick_from and not run.steps[0].done_file.exists() and \
            not (pick and pick.get("candidates") == list(run.row.pick_from)):
        run.state, run.detail = "waiting", "pick of " + " / ".join(run.row.pick_from)
    elif run.row.extra and not run.steps[0].done_file.exists() and \
            not all(set_ready(data, p) for p in run.row.extra):
        run.state = "waiting"
        run.detail = ", ".join(set_name(p) for p in run.row.extra if not set_ready(data, p))


# ---------------------------------------------------------------- drawing
class Paint:
    def __init__(self, on):
        self.on = on

    def __call__(self, text, *codes):
        return f"\033[{';'.join(codes)}m{text}\033[0m" if self.on and codes else text


GREEN, CYAN, YELLOW, RED, DIM, BOLD = "32", "36", "33", "31", "2", "1"
STATE_COLOR = {"done": GREEN, "running": CYAN, "waiting": YELLOW, "failed": RED, "queued": DIM, "skipped": DIM}
STATE_TEXT = {"skipped": "not in this run"}   # the summary line's name for a state, where it isn't the state itself
EIGHTHS = " ▏▎▍▌▋▊▉"


def bar(frac, width):
    """A smooth bar: full blocks, one partial block, then light shade."""
    frac = max(0.0, min(1.0, frac))
    cells = frac * width
    full = int(cells)
    part = EIGHTHS[int((cells - full) * 8)] if full < width else ""
    part = part if part.strip() else ""
    return "█" * full + part + "░" * (width - full - len(part))


def duration(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return "<1m"
    h, m = divmod(seconds // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m"


def cell(run, paint, width):
    """One run as a bar and a short label, padded to width visible characters."""
    b = bar(run.frac, 10)
    if run.state == "done":
        label = f"✓ {run.score:.1f}" if run.score is not None else "✓ done"
    elif run.state == "running":
        label = " · ".join(x for x in (f"{run.frac:3.0%}", run.detail, duration(run.left)) if x)
    elif run.state == "failed":
        label = "✗ failed"
    elif run.state == "waiting":
        label = "waiting for pick" if run.row.pick_from else "waiting for sets"
    elif run.state == "skipped":
        b, label = " " * 10, "not in this run"
    else:
        label = f"queued ~{duration(run.left)}" + ("?" if run.guessed else "")
    text = f"{b} {label}"[:width]
    return paint(text, STATE_COLOR[run.state]) + " " * (width - len(text))


def render(runs, state, color=False, now=None, width=None):
    now = now or time.time()
    paint = Paint(color)
    width = width or shutil.get_terminal_size((110, 40)).columns
    jobs = max(1, int(state.get("jobs") or 1))
    counted = [r for r in runs if r.state not in ("waiting", "skipped")]
    n = {s: sum(r.state == s for r in runs) for s in STATE_COLOR}
    total = sum(1 for _ in counted) or 1
    frac = sum(r.frac for r in counted) / total
    limits, apart, last = state.get("rules") or ({}, [], [])
    eta = eta_seconds(runs, jobs, limits, apart, last)
    guessed = any(r.guessed for r in runs if r.state in ("running", "queued"))
    now_running = {}
    for r in runs:
        if r.state == "running":
            now_running[r.row.model] = now_running.get(r.row.model, 0) + 1
    plan = ("plan running" if state.get("alive") else "plan not running") + \
        (f" · up to {jobs} at a time" if state.get("alive") else "") + \
        (f" · ONLY={state['only']}" if state.get("alive") and state.get("only") else "") + \
        (" · now " + ", ".join(f"{n} {m}" for m, n in now_running.items()) if now_running else "")

    lines = [paint("Experiment table", BOLD) + f"  ·  {plan}  ·  updated {datetime.fromtimestamp(now):%H:%M:%S}", ""]
    big = max(20, min(50, width - 50))
    eta_text = "done" if not eta else f"ETA {'~' if guessed else ''}{duration(eta)}" + \
        (f" (around {datetime.fromtimestamp(now + eta):%a %H:%M})" if state.get("alive") else "")
    lines.append(f"{paint(bar(frac, big), CYAN)} {frac:4.0%}   {n['done']} of {len(runs)} runs done   {eta_text}")
    lines.append("  ·  ".join(paint(f"{n[s]} {STATE_TEXT.get(s, s)}" + (" (for sets)" if s == "waiting" else ""),
                                    STATE_COLOR[s])
                              for s in ("running", "done", "queued", "waiting", "failed", "skipped") if n[s]))
    pres = [r for r in runs if r.first]
    if pres:
        done = sum(r.state == "done" for r in pres)
        left = eta_seconds(pres, jobs, limits, apart)
        lines.append(paint(f"Presentation set (* rows): {done} of {len(pres)} runs done", BOLD) +
                     ("" if done == len(pres) else
                      f"   ETA {'~' if any(r.guessed for r in pres) else ''}{duration(left)}"
                      + (" (+ waiting for the pick)" if any(r.state == "waiting" for r in pres) else "")))
    lines.append("")
    cw = 30
    seeds = sorted({r.seed for r in runs if r.seed is not None}) or [0]
    rw = max([5] + [len(r.row.row) + 2 for r in runs])   # the row column: its longest name, a mark (*) and a space
    head = f"{'row':{rw}}{'model':14}" + "".join(f"{'seed ' + str(s):{cw}}" for s in seeds)
    lines.append(paint(head.rstrip(), DIM))
    by_row = {}
    for r in runs:
        by_row.setdefault(r.row.row, {})[r.seed] = r
    for row, rs in by_row.items():
        first = next(iter(rs.values()))
        cols = [rs[None]] if None in rs else [rs.get(s) for s in seeds]   # a row without a seed: blank
        mark = "*" if any(r.first for r in rs.values()) else ""
        lines.append(f"{row + mark:{rw}}{first.row.model:14}" +
                     "".join(cell(r, paint, cw) if r else " " * cw for r in cols).rstrip())

    waiting = sorted({d for r in runs if r.state == "waiting" and not r.row.pick_from for d in r.detail.split(", ")})
    picks = sorted({r.detail for r in runs if r.state == "waiting" and r.row.pick_from})
    failed = [r.detail for r in runs if r.state == "failed"]
    pick = state.get("pick")
    if waiting or failed or picks or pick:
        lines.append("")
    if pick:
        lines.append(paint(f"MoE pick: {pick['picked']}'s data for the rows that take the best of "
                           f"{', '.join(pick['candidates'])}. ", BOLD) + pick["reason"])
    for p in picks:
        lines.append(paint(f"Waiting for the {p} (python -m baselines.pick_best, once every seed of them is done)",
                           YELLOW))
    if waiting:
        lines.append(paint("Waiting for these sets to be made: ", YELLOW) + ", ".join(waiting))
    if failed:
        lines.append(paint("Failed (log in runs/baselines/logs/<step>.log; run the plan again to retry): ", RED)
                     + ", ".join(failed))
    if guessed:
        lines.append(paint("~ and ? = a rough guess until that kind of step has finished for that model.", DIM))
    return "\n".join(lines)


def collect_runs(table=TABLE, runs=None, data=None, now=None):
    runs = runs or runs_dir()
    data = data or data_root()
    logs = runs / "logs"
    state = read_state(logs)
    state["rules"] = rules_from_state(state, table)
    wanted = state.get("steps", "train,manual").split(",")
    rows = [r for r in read_table(table) if not r.optional or state.get("optional")
            or any(run_folder(runs, r, s).exists() for s in r.seeds)]
    all_runs = make_runs(rows, runs, logs, wanted)
    typical = typical_times(all_runs, logs)
    now = now or time.time()
    try:
        state["pick"] = json.loads((runs / "moe_pick.json").read_text())
    except (FileNotFoundError, ValueError):
        state["pick"] = None
    first = set(read_first(table))
    for run in all_runs:
        run.first = (run.row.row, run.seed) in first
        assess(run, logs, data, typical, state.get("alive", False), now, state["pick"], state.get("only", ""))
    return all_runs, state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", action="store_true", help="redraw every --every seconds until Ctrl+C")
    p.add_argument("--every", type=float, default=30)
    p.add_argument("--table", default=str(TABLE))
    p.add_argument("--no-color", action="store_true")
    args = p.parse_args(argv)
    color = sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ
    while True:
        runs, state = collect_runs(args.table)
        text = render(runs, state, color)
        if not args.watch:
            print(text)
            return
        sys.stdout.write("\033[H\033[2J" + text + "\n")
        sys.stdout.flush()
        try:
            time.sleep(args.every)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
