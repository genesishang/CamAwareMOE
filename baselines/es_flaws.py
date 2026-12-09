"""BLV flaws on the real ImageNet-ES training photos (row blv, EXPERIMENT_CHOICES.md 14).

    python -m baselines.es_flaws            # once, on the machine with the VizWiz flaw split: count the rates
    python -m baselines.es_flaws --show     # print the rates in use

Each ES training photo gets framing, blur, rotation and obscured, each rolled on its own at the rate VizWiz photos
show it, so a photo can get none, one or several flaws (like real photos by blind and low-vision users). New flaws
are drawn every time a photo is loaded, so every epoch. The photo keeps its real camera settings. The flaws are made
by the current flaw model (configs/baselines/flaw_model.json, version 3), in apply_flaws' order (geometric first, then
blur). Only training photos: the ES tune and test photos are never damaged.

The rates are counted on the VizWiz flaw split's fit photos (baselines.flaw_split: no test photo or near-duplicate of
one), over the photos whose flags are known: VIZWIZ_COUNTS in augment.py come from the test photos and are never used.
They are saved in configs/baselines/es_blv_rates.json; training refuses to start without it.

The MoE's flaw teacher (--moe-flaw-teacher) uses TEACHER_EXPERT: clean -> e0, blur -> e1, framing -> e2,
rotation / obscured -> e3. A photo with several flaws has its target spread evenly over its (distinct) experts.
"""
import argparse
import json
from pathlib import Path

import torch

from camawaremoe.utils.paths import REPO_ROOT

from .augment import apply_flaws, flaw_name

ES_FLAWS = ("framing", "blur", "rotation", "obscured")
FLAG = {"framing": "FRM", "blur": "BLR", "rotation": "ROT", "obscured": "OBS"}
RATES_JSON = REPO_ROOT / "configs" / "baselines" / "es_blv_rates.json"
ES_FLAW_MODES = ("none", "blv")
TEACHER_EXPERT = {"clean": 0, "blur": 1, "framing": 2, "rotation": 3, "obscured": 3}


def count_rates(rows):
    """{flaw: share of photos flagged with it} over rows ({flags: "BLR|FRM" / "none" / "unknown"}) whose flags are
    known, and how many photos that is."""
    known = [set(r["flags"].split("|")) for r in rows if r["flags"] != "unknown"]
    if not known:
        raise ValueError("no photo with known flags")
    return {f: round(sum(FLAG[f] in s for s in known) / len(known), 4) for f in ES_FLAWS}, len(known)


def load_rates(path=RATES_JSON):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found: count the rates first with python -m baselines.es_flaws (needs the "
                         "VizWiz flaw split, python -m baselines.flaw_split)")
    rates = json.loads(path.read_text())["rates"]
    if set(rates) != set(ES_FLAWS) or not all(0 <= v <= 1 for v in rates.values()):
        raise ValueError(f"{path}: rates must be numbers in [0, 1] for {', '.join(ES_FLAWS)}, got {rates}")
    return rates


def roll_flaws(rng, rates):
    """The flaws one photo gets: each of ES_FLAWS on its own with its rate (possibly none)."""
    return [f for f in ES_FLAWS if rng.random() < rates[f]]


def blv_flaws(img, rng, rates, fm=None):
    """(image, name): the rolled flaws applied ("clean" if none rolled, else e.g. "blur+framing")."""
    names = roll_flaws(rng, rates)
    if not names:
        return img, "clean"
    return apply_flaws(img, names, rng, fm), flaw_name(names)


def teacher_target(flaw):
    """The router's target for one ES photo: (4,) spread evenly over the experts of its flaws, or None for a name
    that isn't clean or a combination of ES_FLAWS."""
    parts = flaw.split("+")
    if not all(p in TEACHER_EXPERT for p in parts):
        return None
    experts = sorted({TEACHER_EXPERT[p] for p in parts})
    t = torch.zeros(len(set(TEACHER_EXPERT.values())))
    t[experts] = 1 / len(experts)
    return t


def teacher_targets(info):
    """(targets (B, 4), mask (B,)): soft targets for the ES photos (source "es") of a batch; Tiny and synthetic
    images get none (mask False, target 0)."""
    flaws = info["flaw"]
    sources = info.get("source", ["tiny"] * len(flaws))
    rows, mask = [], []
    for flaw, src in zip(flaws, sources, strict=True):
        t = teacher_target(flaw) if src == "es" else None
        mask.append(t is not None)
        rows.append(t if t is not None else torch.zeros(len(set(TEACHER_EXPERT.values()))))
    return torch.stack(rows), torch.tensor(mask)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(RATES_JSON))
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--show", action="store_true", help="print the saved rates, count nothing")
    args = p.parse_args(argv)
    if args.show:
        print(json.dumps(json.loads(Path(args.out).read_text()), indent=2))
        return
    from .flaw_split import split_rows
    rates, n = count_rates(split_rows("fit", args.index))
    out = {"rates": rates, "n_photos": n,
           "counted_on": "vizwiz_flaw_split.csv split == fit (no test photo or near-duplicate), photos with known "
                         "flags; share of photos flagged with each flaw (FRM, BLR, ROT, OBS)"}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"{n} fit photos: " + ", ".join(f"{f} {v:.3f}" for f, v in rates.items()) + f". Saved {args.out}")


if __name__ == "__main__":
    main()
