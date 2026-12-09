"""The experiment table, configs/baselines/experiments.yaml: the one reader of it.

    python -m baselines.table           # a readable overview: each question, its runs, and what they train on
    python -m baselines.table --plan    # the flat lines scripts/baselines_plan.sh reads

The YAML names its real datasets (sources), the generators that made the synthetic sets, the sets themselves
(data), the damage kinds and the experiments; every name it uses must be defined in it, and every trained run must
train on tiny_train and es_train_scenes (baselines.train always loads both), or loading fails. Damage lists turn
into the trainer's modes: [] -> clean, [ours] -> mixed, [augmix] -> augmix, [ours, augmix] -> augmix+mixed; extra
damage [] -> none, [geometric] -> geometric. An experiment's seeds (default 0, 1, 2) and wave (default 1: the plan runs
wave 1, every seed, before wave 2) come from defaults unless it sets them; a run may set its own seeds, which win over
its experiment's. gpu: last names the models the plan runs after everything else.

es_damage (default []) is damage on the real ES training photos: [] -> none, [blv] -> --es-flaws blv (row blv,
EXPERIMENT_CHOICES.md 14).

MoE runs (model: moe, EXPERIMENT_CHOICES.md 13) may set moe: {gates, settings, flaw_labels, flaw_teacher, nudge,
balance_weight} (the defaults are the default MoE: router, kl, false, false, 0.01, 0.01; nudge and balance_weight take
any number >= 0, the tuning grid of row 23, EXPERIMENT_CHOICES.md 13.11; flaw_teacher needs es_damage [blv]). An
experiment with data_from: {best_of: [rows], by: es_tune_auto} gives no trains_on: its runs train on the data of
whichever of those rows scored best (python -m baselines.pick_best, which the plan runs once they're all finished), so
its data is only known then.

first: {runs: {row: [seeds]}} names the presentation set (EXPERIMENT_CHOICES.md 13.10): the plan runs those before every
other run, and their ES-test manual tests after all of them.
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from camawaremoe.utils.paths import REPO_ROOT

TABLE = REPO_ROOT / "configs" / "baselines" / "experiments.yaml"
REAL = ("tiny_train", "es_train_scenes")   # baselines.train loads both for every trained run
MODES = {(): "clean", ("ours",): "mixed", ("augmix",): "augmix", ("ours", "augmix"): "augmix+mixed"}
EXTRA_MODES = {(): "none", ("geometric",): "geometric"}
ES_MODES = {(): "none", ("blv",): "blv"}
MOE_OPTIONS = {"gates": ("router", "fixed"), "settings": ("kl", "dropout", "none"), "flaw_labels": (False, True),
               "flaw_teacher": (False, True)}
MOE_FLAGS = ("flaw_labels", "flaw_teacher")   # on/off options: --moe-flaw-labels, --moe-flaw-teacher
MOE_NUMBERS = ("nudge", "balance_weight")   # any number >= 0 (row 23's grid)
MOE_DEFAULTS = {"gates": "router", "settings": "kl", "flaw_labels": False, "flaw_teacher": False, "nudge": 0.01,
                "balance_weight": 0.01}
PICK_BY = ("es_tune_auto",)


@dataclass
class Row:
    row: str
    model: str
    mode: str = ""
    extra: list = field(default_factory=list)   # set paths under the data root
    extra_mode: str = "none"
    optional: bool = False
    pretrained: bool = False
    extra_names: list = field(default_factory=list)   # the data entries behind extra
    experiment: dict = field(default_factory=dict, repr=False)
    trains_on: list = field(default_factory=list)
    damage: list = field(default_factory=list)
    extra_damage: list = field(default_factory=list)
    es_damage: list = field(default_factory=list)   # damage on the real ES training photos ([] or [blv])
    seeds: tuple = (0, 1, 2)
    wave: int = 1
    moe: dict = field(default_factory=dict)      # the MoE options that differ from the default MoE
    pick_from: tuple = ()                        # data_from: best_of rows (data known only after the pick)
    pick_by: str = ""

    @property
    def train_args(self):
        """The baselines.train options for this run's ES damage and MoE options."""
        out = [f"--es-flaws={ES_MODES[tuple(self.es_damage)]}"] if self.es_damage else []
        for k, v in self.moe.items():
            out.append(f"--moe-{k.replace('_', '-')}" if k in MOE_FLAGS else f"--moe-{k.replace('_', '-')}={v}")
        return out


def load(path=TABLE):
    """The YAML, checked: every name it uses is defined."""
    t = yaml.safe_load(Path(path).read_text())
    sources, gens, data = t["sources"], t["generators"], t["data"]

    def check(names, known, where):
        for n in names:
            if n not in known:
                raise ValueError(f"{path}: {where}: unknown name {n!r}")

    for name, g in gens.items():
        check(g["trained_on"]["data"], sources, f"generator {name}")
    for name, d in data.items():
        if d.get("generator") not in (None, "none"):
            check([d["generator"]], gens, f"data {name}")
        check(d["inputs"]["data"], sources, f"data {name}")
    return t


def read_table(path=TABLE):
    """The runs in plan order (pretrained first), as Row objects."""
    t = load(path)
    sources, data, kinds, defaults = t["sources"], t["data"], t["damage_kinds"], t.get("defaults", {})
    pretrained, trained = [], []
    for e in t["experiments"]:
        for row, r in e["runs"].items():
            r = {"model": r} if isinstance(r, str) else r
            trains_on = list(r.get("trains_on", e.get("trains_on", [])))
            damage = list(r.get("damage", e.get("damage", defaults.get("damage", ["ours"]))))
            extra_damage = list(r.get("extra_damage", e.get("extra_damage", defaults.get("extra_damage", []))))
            es_damage = list(r.get("es_damage", e.get("es_damage", defaults.get("es_damage", []))))
            where = f"run {row}"
            seeds = tuple(int(s) for s in r.get("seeds", e.get("seeds", defaults.get("seeds", [0, 1, 2]))))
            wave = int(e.get("wave", defaults.get("wave", 1)))
            if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
                raise ValueError(f"{path}: {where}: seeds must be distinct whole numbers from 0, not {list(seeds)}")
            moe = dict(r.get("moe") or {})
            for k, v in moe.items():
                if k in MOE_NUMBERS:
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                        raise ValueError(f"{path}: {where}: moe option {k} must be a number >= 0, not {v!r}")
                    continue
                if k not in MOE_OPTIONS or v not in MOE_OPTIONS[k]:
                    raise ValueError(f"{path}: {where}: moe option {k}: {v!r} isn't one the trainer has "
                                     f"({ {k: list(v) for k, v in MOE_OPTIONS.items()} })")
            if moe and r["model"] != "moe":
                raise ValueError(f"{path}: {where}: moe options need model: moe")
            if moe.get("gates") == "fixed" and (moe.get("flaw_labels") or "settings" in moe or "balance_weight" in moe):
                raise ValueError(f"{path}: {where}: fixed gates have no router, so no settings, flaw labels or "
                                 "load balancing")
            if moe.get("flaw_teacher") and (moe.get("gates") == "fixed" or moe.get("flaw_labels")
                                            or tuple(es_damage) != ("blv",)):
                raise ValueError(f"{path}: {where}: flaw_teacher needs the router and es_damage [blv], and no "
                                 "flaw_labels")
            moe = {k: v for k, v in moe.items() if MOE_DEFAULTS[k] != v}
            if "data_from" in e:
                trained.append(_picked_row(path, e, str(row), r, moe, seeds, wave))
                continue
            if not trains_on:
                pretrained.append(Row(str(row), r["model"], pretrained=True, experiment=e))
                continue
            for n in trains_on:
                if n not in sources and n not in data:
                    raise ValueError(f"{path}: {where}: unknown name {n!r}")
            missing = [n for n in REAL if n not in trains_on]
            if missing:
                raise ValueError(f"{path}: {where} must train on {', '.join(missing)} (baselines.train always does)")
            for n in damage + extra_damage + es_damage:
                if n not in kinds:
                    raise ValueError(f"{path}: {where}: unknown damage {n!r}")
            if tuple(damage) not in MODES:
                raise ValueError(f"{path}: {where}: damage {damage} isn't one the trainer has ({list(MODES)})")
            if tuple(extra_damage) not in EXTRA_MODES:
                raise ValueError(f"{path}: {where}: extra damage {extra_damage} isn't one the trainer has")
            if tuple(es_damage) not in ES_MODES:
                raise ValueError(f"{path}: {where}: ES damage {es_damage} isn't one the trainer has")
            extra = [n for n in trains_on if n not in REAL]
            for n in extra:
                if n not in data:
                    raise ValueError(f"{path}: {where}: {n!r} is a source; only synthetic sets can be extra data")
            trained.append(Row(str(row), r["model"], MODES[tuple(damage)],
                               [p for n in extra for p in data[n]["sets"]], EXTRA_MODES[tuple(extra_damage)],
                               optional=bool(e.get("optional")), extra_names=extra, experiment=e,
                               trains_on=trains_on, damage=damage, extra_damage=extra_damage, es_damage=es_damage,
                               seeds=seeds,
                               wave=wave, moe=moe))
    known = {r.row: r for r in trained}
    for r in trained:
        for src in r.pick_from:
            if src not in known or known[src].pick_from:
                raise ValueError(f"{path}: run {r.row}: data_from row {src!r} isn't a trained run with its own data")
            if known[src].wave >= r.wave:
                raise ValueError(f"{path}: run {r.row}: must be in a later wave than {src} (it waits for its score)")
    _first(t, known, path)
    return pretrained + trained


def _first(t, runs, path):
    """The table's first: as [(row, seed)] in run order, checked against the trained runs."""
    out = []
    for row, seeds in ((t.get("first") or {}).get("runs") or {}).items():
        row = str(row)
        if row not in runs:
            raise ValueError(f"{path}: first: {row!r} isn't a trained run")
        for s in seeds:
            if int(s) not in runs[row].seeds:
                raise ValueError(f"{path}: first: run {row} has no seed {s} (its seeds: {list(runs[row].seeds)})")
            out.append((row, int(s)))
    # run order: wave, then seed, then as listed (2d / 3d / 4d seed 0, then seed 1, ...; 8 and 9a after, wave 3)
    order = {row: i for i, (row, _) in enumerate(out)}
    return sorted(out, key=lambda rs: (runs[rs[0]].wave, rs[1], order[rs[0]]))


def _picked_row(path, e, row, r, moe, seeds, wave):
    """A run whose data is the best of other rows' (data_from)."""
    where = f"run {row}"
    src = e["data_from"]
    for k in ("trains_on", "damage", "extra_damage", "es_damage"):
        if k in e or k in r:
            raise ValueError(f"{path}: {where}: data_from takes its data from the picked row, so no {k}")
    best_of, by = [str(x) for x in src.get("best_of", [])], src.get("by", "es_tune_auto")
    if len(best_of) < 2 or by not in PICK_BY:
        raise ValueError(f"{path}: {where}: data_from needs best_of (2 or more rows) and by: one of {list(PICK_BY)}")
    return Row(row, r["model"], "@pick", optional=bool(e.get("optional")), experiment=e, seeds=seeds, wave=wave,
               moe=moe, pick_from=tuple(best_of), pick_by=by)


def read_first(path=TABLE):
    """The presentation set: [(row, seed)] in the order the plan runs them (checked: trained rows, their own seeds)."""
    return _first(load(path), {r.row: r for r in read_table(path) if not r.pretrained}, path)


def read_rules(path=TABLE):
    """The GPU rules: ({model: most at once}, [(model, model) never together]), limits in run order."""
    gpu = load(path).get("gpu", {})
    return dict(gpu.get("limits", {})), [tuple(p) for p in gpu.get("apart", [])]


def read_last(path=TABLE):
    """The models the plan runs after every other run (gpu: last)."""
    return list(load(path).get("gpu", {}).get("last", []))


def plan_lines(path=TABLE):
    """What scripts/baselines_plan.sh reads, one item per line:
        set <name> <paths joined by commas> [made_by_plan]
        limit <model> <n> / apart <model> <model> / last <model> / first <row> <seed>
        pretrained <row> <model>
        row <row> <model> <mode> <extra set names joined by commas, or -> <extra mode> <seeds joined by commas>
            <wave> <baselines.train options joined by commas, or -> [optional]
    A data_from run's mode, sets and extra mode are @pick, @pick:<rows joined by +> and @pick: the plan fills them
    in from python -m baselines.pick_best."""
    t, rows = load(path), read_table(path)
    out = []
    for name, d in t["data"].items():
        out.append(f"set {name} {','.join(d['sets'])}{' made_by_plan' if d.get('made_by_plan') else ''}")
    limits, apart = read_rules(path)
    out += [f"limit {m} {n}" for m, n in limits.items()]
    out += [f"apart {a} {b}" for a, b in apart]
    out += [f"last {m}" for m in read_last(path)]
    out += [f"first {row} {seed}" for row, seed in read_first(path)]
    for r in rows:
        if r.pretrained:
            out.append(f"pretrained {r.row} {r.model}")
        else:
            extra = f"@pick:{'+'.join(r.pick_from)}" if r.pick_from else (",".join(r.extra_names) or "-")
            extra_mode = "@pick" if r.pick_from else r.extra_mode
            out.append(f"row {r.row} {r.model} {r.mode} {extra} {extra_mode} {','.join(map(str, r.seeds))} {r.wave}"
                       f" {','.join(r.train_args) or '-'}{' optional' if r.optional else ''}")
    return out


def overview(path=TABLE):
    """Each experiment: its question, its runs, its damage and what it trains on, resolved down to the generators
    and the datasets they were trained on."""
    t, rows = load(path), read_table(path)
    sources, gens, data, kinds = t["sources"], t["generators"], t["data"], t["damage_kinds"]
    lines = []

    def describe(r, pad):
        if r.pretrained:
            lines.append(f"{pad}trains on   nothing: ImageNet weights, tested as they are")
            return
        if r.model == "moe":
            opts = {**MOE_DEFAULTS, **r.moe}
            if opts["gates"] == "fixed":
                opts["settings"] = "none"   # no router to read them
            lines.append(f"{pad}MoE         gates {opts['gates']}, settings {opts['settings']}, flaw labels "
                         f"{'on' if opts['flaw_labels'] else 'off'}, nudge {opts['nudge']}, load balancing "
                         f"{opts['balance_weight']}" + (", flaw teacher on" if opts["flaw_teacher"] else ""))
        if r.pick_from:
            lines.append(f"{pad}trains on   the data of the best of {', '.join(r.pick_from)} (by {r.pick_by}; "
                         "python -m baselines.pick_best)")
            return
        lines.append(f"{pad}damage      {' then '.join(r.damage) or 'none (clean)'} on Tiny; "
                     f"{' then '.join(r.extra_damage) or 'none'} on the extra sets"
                     + (f"; {' then '.join(r.es_damage)} on the ES training photos" if r.es_damage else ""))
        for i, n in enumerate(r.trains_on):
            head = "trains on" if i == 0 else ""
            if n in sources:
                lines.append(f"{pad}{head:<11} {n:<18} {sources[n]['about']}")
                continue
            d = data[n]
            g = gens.get(d.get("generator"))
            made = "no generator"
            if g:
                made = (f"{d['generator']} (trained on {', '.join(g['trained_on']['data'])}"
                        f"{', unconfirmed' if g['trained_on'].get('unconfirmed') else ''})")
            lines.append(f"{pad}{head:<11} {n:<18} {d['images'] // 1000}k  {made} <- {d['inputs']['about']}"
                         f"{'; ' + d['settings'] if d.get('settings') else ''}")

    for e in t["experiments"]:
        mine = [r for r in rows if r.experiment["id"] == e["id"]]
        compare = f"   compare with {', '.join(map(str, e['compare_with']))}" if e.get("compare_with") else ""
        lines.append(f"{str(e['id']) + ' ':<3}{e['question']}{'  (optional)' if e.get('optional') else ''}{compare}")
        # Runs that only name a model share the experiment's data; others are shown one by one.
        plain = [r for r in mine if isinstance(e["runs"][_key(e, r.row)], str)]
        if plain:
            note = "no training" if plain[0].pretrained else seeds_text(plain[0])
            lines.append(f"   runs        {' · '.join(f'{r.row} {r.model}' for r in plain)}  ({note})")
            describe(plain[0], "   ")
        for r in mine:
            if r not in plain:
                lines.append(f"   run {r.row:<7} {r.model}, {seeds_text(r)}")
                describe(r, "      ")
        lines.append("")
    lines.append("Damage: " + "; ".join(f"{k} = {v}" for k, v in kinds.items()))
    return "\n".join(lines)


def seeds_text(r):
    s = ", ".join(map(str, r.seeds))
    return (f"seed {s}" if len(r.seeds) == 1 else f"seeds {s}") + (f", wave {r.wave}" if r.wave != 1 else "")


def _key(e, row):
    """The runs key for a row (YAML reads 5 or 11 as a number)."""
    return next(k for k in e["runs"] if str(k) == row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default=str(TABLE))
    p.add_argument("--plan", action="store_true", help="the flat lines scripts/baselines_plan.sh reads")
    args = p.parse_args(argv)
    print("\n".join(plan_lines(args.table)) if args.plan else overview(args.table))


if __name__ == "__main__":
    main()
