"""The experiment table, configs/baselines/experiments.yaml: the one reader of it.

    python -m baselines.table           # a readable overview: each question, its runs, and what they train on
    python -m baselines.table --plan    # the flat lines scripts/baselines_plan.sh reads

The YAML names its real datasets (sources), the generators that made the synthetic sets, the sets themselves
(data), the damage kinds and the experiments; every name it uses must be defined in it, and every trained run must
train on tiny_train and es_train_scenes (baselines.train always loads both), or loading fails. Damage lists turn
into the trainer's modes: [] -> clean, [ours] -> mixed, [augmix] -> augmix, [ours, augmix] -> augmix+mixed; extra
damage [] -> none, [geometric] -> geometric. An experiment's seeds (default 0, 1, 2) and wave (default 1: the plan runs
wave 1, every seed, before wave 2) come from defaults unless it sets them; gpu: last names the models the plan runs
after everything else.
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
    seeds: tuple = (0, 1, 2)
    wave: int = 1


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
            where = f"run {row}"
            seeds = tuple(int(s) for s in e.get("seeds", defaults.get("seeds", [0, 1, 2])))
            wave = int(e.get("wave", defaults.get("wave", 1)))
            if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
                raise ValueError(f"{path}: {where}: seeds must be distinct whole numbers from 0, not {list(seeds)}")
            if not trains_on:
                pretrained.append(Row(str(row), r["model"], pretrained=True, experiment=e))
                continue
            for n in trains_on:
                if n not in sources and n not in data:
                    raise ValueError(f"{path}: {where}: unknown name {n!r}")
            missing = [n for n in REAL if n not in trains_on]
            if missing:
                raise ValueError(f"{path}: {where} must train on {', '.join(missing)} (baselines.train always does)")
            for n in damage + extra_damage:
                if n not in kinds:
                    raise ValueError(f"{path}: {where}: unknown damage {n!r}")
            if tuple(damage) not in MODES:
                raise ValueError(f"{path}: {where}: damage {damage} isn't one the trainer has ({list(MODES)})")
            if tuple(extra_damage) not in EXTRA_MODES:
                raise ValueError(f"{path}: {where}: extra damage {extra_damage} isn't one the trainer has")
            extra = [n for n in trains_on if n not in REAL]
            for n in extra:
                if n not in data:
                    raise ValueError(f"{path}: {where}: {n!r} is a source; only synthetic sets can be extra data")
            trained.append(Row(str(row), r["model"], MODES[tuple(damage)],
                               [p for n in extra for p in data[n]["sets"]], EXTRA_MODES[tuple(extra_damage)],
                               optional=bool(e.get("optional")), extra_names=extra, experiment=e,
                               trains_on=trains_on, damage=damage, extra_damage=extra_damage, seeds=seeds,
                               wave=wave))
    return pretrained + trained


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
        limit <model> <n> / apart <model> <model> / last <model>
        pretrained <row> <model>
        row <row> <model> <mode> <extra set names joined by commas, or -> <extra mode> <seeds joined by commas>
            <wave> [optional]"""
    t, rows = load(path), read_table(path)
    out = []
    for name, d in t["data"].items():
        out.append(f"set {name} {','.join(d['sets'])}{' made_by_plan' if d.get('made_by_plan') else ''}")
    limits, apart = read_rules(path)
    out += [f"limit {m} {n}" for m, n in limits.items()]
    out += [f"apart {a} {b}" for a, b in apart]
    out += [f"last {m}" for m in read_last(path)]
    for r in rows:
        if r.pretrained:
            out.append(f"pretrained {r.row} {r.model}")
        else:
            out.append(f"row {r.row} {r.model} {r.mode} {','.join(r.extra_names) or '-'} {r.extra_mode}"
                       f" {','.join(map(str, r.seeds))} {r.wave}{' optional' if r.optional else ''}")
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
        lines.append(f"{pad}damage      {' then '.join(r.damage) or 'none (clean)'} on Tiny; "
                     f"{' then '.join(r.extra_damage) or 'none'} on the extra sets")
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
        lines.append(f"{e['id']:<3}{e['question']}{'  (optional)' if e.get('optional') else ''}{compare}")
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
