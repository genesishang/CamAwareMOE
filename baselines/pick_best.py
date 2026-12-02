"""Pick the data for the MoE's ablations (rows 8, 9a-c): the best of 2d / 3d / 4d (EXPERIMENT_CHOICES.md 13).

    python -m baselines.pick_best                      # pick (or check the pick) and say why
    python -m baselines.pick_best --plan               # the same, then one line for scripts/baselines_plan.sh

For each candidate row it reads every seed's full ES-tune auto score (summary.json's es_tune_full, with best.pt) and
picks the row with the best mean; a tie goes to the row named first. ES-tune is validation: the test sets are never
looked at. It refuses (exit 3) until every seed of every candidate has its score.

It writes, under <data root>/runs/baselines/:
    moe_pick.json   the candidates, every seed's score, the means, the pick, the reason, its data and when; a pick that
                    differs from an earlier one keeps the earlier one under "previous" (and says so: runs trained on
                    it may need redoing)
    moe_pick.md     the same as a dated entry for EXPERIMENT_CHOICES.md 13.8 (the pick log)
The remote UI's Tiny ImageNet baselines → Results copies both back to the Mac and shows the entry.
--plan prints, last: <mode> <extra set names joined by commas, or -> <extra mode> <picked row>
"""
import argparse
import json
import sys
from datetime import datetime

from .common import runs_dir
from .table import TABLE, read_table

EXIT_NOT_READY = 3


def seed_score(folder, by):
    """A finished run's score (None if it isn't finished): the full ES-tune check with best.pt."""
    try:
        summary = json.loads((folder / "summary.json").read_text())
    except (FileNotFoundError, ValueError):
        return None
    if by == "es_tune_auto":
        return (summary.get("es_tune_full") or {}).get("auto")
    raise ValueError(f"unknown score {by!r}")


def pick(candidates, by="es_tune_auto", table=TABLE, runs=None):
    """{picked, scores, ...} for the candidate rows; raises LookupError naming the runs that aren't finished."""
    runs = runs or runs_dir()
    rows = {r.row: r for r in read_table(table)}
    scores, missing = {}, []
    for c in candidates:
        r = rows.get(c)
        if r is None or r.pretrained or r.pick_from:
            raise ValueError(f"{c} isn't a trained row with its own data")
        per_seed = {}
        for s in r.seeds:
            v = seed_score(runs / f"exp{c}_{r.model}_s{s}", by)
            if v is None:
                missing.append(f"exp{c}_{r.model}_s{s}")
            else:
                per_seed[str(s)] = float(v)
        scores[c] = {"seeds": per_seed, "mean": sum(per_seed.values()) / len(per_seed) if per_seed else None}
    if missing:
        raise LookupError(f"not finished yet (no {by} in summary.json): {', '.join(missing)}")
    best = max(candidates, key=lambda c: (scores[c]["mean"], -candidates.index(c)))
    ranked = sorted(candidates, key=lambda c: -scores[c]["mean"])
    gaps = ", ".join(f"{c} {scores[c]['mean']:.2f}" for c in ranked)
    tie = [c for c in candidates if c != best and scores[c]["mean"] == scores[best]["mean"]]
    reason = (f"{best} has the best mean {by} over its {len(scores[best]['seeds'])} seeds ({gaps})"
              + (f"; tied with {', '.join(tie)}, the first named wins" if tie else "") + ".")
    r = rows[best]
    data = {"trains_on": r.trains_on, "mode": r.mode, "extra_names": r.extra_names, "extra": r.extra,
            "extra_mode": r.extra_mode, "damage": r.damage, "extra_damage": r.extra_damage}
    return {"candidates": list(candidates), "by": by, "picked": best, "scores": scores, "reason": reason,
            "data": data, "time": datetime.now().isoformat(timespec="seconds")}


def choices_entry(p):
    """A dated EXPERIMENT_CHOICES.md entry for the pick."""
    lines = [f"- **{p['time'][:10]}: rows 8 / 9a-c train on {p['picked']}'s data.** {p['reason']}",
             f"  - Scores ({p['by']}, full ES-tune with best.pt, per seed): " + "; ".join(
                 f"{c}: " + ", ".join(f"s{s} {v:.2f}" for s, v in p["scores"][c]["seeds"].items())
                 + f" (mean {p['scores'][c]['mean']:.2f})" for c in p["candidates"]),
             f"  - That data: trains on {', '.join(p['data']['trains_on'])}; damage "
             f"{' then '.join(p['data']['damage']) or 'none'} on Tiny, "
             f"{' then '.join(p['data']['extra_damage']) or 'none'} on the extra sets.",
             f"  - Written by python -m baselines.pick_best at {p['time']} (runs/baselines/moe_pick.json)."]
    if p.get("previous"):
        lines.append(f"  - Replaces the earlier pick {p['previous']['picked']} ({p['previous']['time']}): rows 8 / 9 "
                     "runs trained on that data need redoing.")
    return "\n".join(lines) + "\n"


def record(p, runs=None):
    """Write moe_pick.json and moe_pick.md, keeping an earlier, different pick under previous."""
    runs = runs or runs_dir()
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / "moe_pick.json"
    try:
        old = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        old = None
    if old and old.get("picked") == p["picked"] and old.get("scores") == p["scores"]:
        return old, False                       # the same pick from the same scores: nothing new
    if old and old.get("picked") != p["picked"]:
        p["previous"] = {k: old.get(k) for k in ("picked", "time", "reason")}
    elif old and old.get("previous"):
        p["previous"] = old["previous"]
    path.write_text(json.dumps(p, indent=2))
    (runs / "moe_pick.md").write_text(choices_entry(p))
    return p, True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="candidates", default="2d,3d,4d", help="the candidate rows, comma-separated")
    ap.add_argument("--by", default="es_tune_auto")
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--runs", help="run folders (default: <data root>/runs/baselines)")
    ap.add_argument("--plan", action="store_true", help="end with the line scripts/baselines_plan.sh reads")
    args = ap.parse_args(argv)
    runs = runs_dir(args.runs)
    try:
        p = pick([c for c in args.candidates.split(",") if c], args.by, args.table, runs)
    except LookupError as e:
        print(f"No pick yet: {e}", file=sys.stderr)
        sys.exit(EXIT_NOT_READY)
    p, new = record(p, runs)
    print(f"{'Picked' if new else 'Pick unchanged'}: {p['reason']}", file=sys.stderr)
    if p.get("previous") and new:
        print(f"WARNING: the pick changed from {p['previous']['picked']}: rows 8 / 9 runs trained on the old data "
              "need redoing (their config.json says data_from).", file=sys.stderr)
    if new:
        print(f"Saved {runs / 'moe_pick.json'} and {runs / 'moe_pick.md'} (the entry for EXPERIMENT_CHOICES.md 13.8; "
              "the remote UI's Baselines → Results copies both to the Mac).", file=sys.stderr)
    if args.plan:
        d = p["data"]
        print(f"{d['mode']} {','.join(d['extra_names']) or '-'} {d['extra_mode']} {p['picked']}")


if __name__ == "__main__":
    main()
