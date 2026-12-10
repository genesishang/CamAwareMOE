"""Gather every run into one table: one row per model, mean ± std over seeds.

    python -m baselines.collect
    python -m baselines.collect --out results/mobilenet_baselines     # refresh the copy in git

Reads, for every run folder in <data root>/runs/baselines/:
    config.json        how the run was trained (baselines.train)
    summary.json       best epoch and the full ES-tune check (baselines.train)
    history.json       Tiny held-out accuracy per epoch (baselines.train)
    test_summary.json  ES-test auto and VizWiz accuracy (baselines.test)
    test_summary_manual.json  ES-test manual accuracy (baselines.test --tag manual)
    test_summary_vizwiz200.json  VizWiz over all 200 Tiny classes (baselines.test --tests vizwiz_200 --tag vizwiz200)
    test_summary_manual_settings.json  MoE only: ES-test manual with the router reading the real settings
                       (--tag manual_settings): the upper bound column, never a result (EXPERIMENT_CHOICES.md 13)
and writes (to --out, default the same folder):
    baseline_runs.csv      one line per run (seed)
    baseline_results.csv   one line per model (seeds averaged)
    baseline_results.md    the table, then VizWiz accuracy per flaw
    baseline_results_vizwiz_flaws.csv  VizWiz accuracy per flaw, one line per model and score (55 / 200 classes)
One row per experiment-table row (EXPERIMENT_CHOICES.md 12; config.json's experiment, pretrained_only* folders are
row 1), first in table order; then the runs made without --experiment, one row per model, training data, mode and
extra sets. "tiny+es (manual)" runs used only the manual-settings ES photos (before 2026-11-30), "tiny+es (manual +
auto)" both. Runs that are not finished yet get blank cells. Folders named smoke_* (and folders that aren't runs)
are skipped.

VizWiz accuracy per flaw (to see which flaws of photos taken by blind and low-vision people hurt most): the same rows,
for the 55-class and the 200-class VizWiz score, from the by_flag that baselines.test saves. Each flaw's cell is the
accuracy on the photos carrying that VizWiz flag (BLR blur, DRK dark, BRT bright, FRM framing, OBS obstruction,
ROT rotation, OTH other) and, in brackets, the change from the row's photos flagged none (no flaw); "Hurts most" is
the flaw with the largest drop. A photo can carry several flags. unknown = photos VizWiz gives no flags for.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from .common import runs_dir, set_name

METRICS = [  # (column, key in the per-run record)
    ("Tiny held-out clean %", "holdout_clean"),
    ("Tiny held-out damaged %", "holdout_damaged"),
    ("ES-tune auto %", "es_tune_auto"),
    ("ES-test auto % (10,000)", "es_test_auto"),
    ("VizWiz % (55 classes)", "vizwiz"),
    ("VizWiz % (200 classes)", "vizwiz_200"),
    ("ES-test manual % (54,000)", "es_test_manual"),
    ("ES-test manual, with settings % (upper bound, MoE)", "es_test_manual_settings"),
]
MODE_ORDER = ["clean", "mixed", "flaws", "camera", "geometric", "augmix", "augmix+mixed"]
# pretrained_only* folders (baselines.test --pretrained-only): the model, and its experiment-table row.
PRETRAINED = {"pretrained_only_resnet50": ("resnet50", "1a"), "pretrained_only_resnet152": ("resnet152", "1b"),
              "pretrained_only": ("mobilenet_v3", "1c")}
KEY = ["Experiment", "Model", "Training data", "Mode", "Extra", "Seeds"]
# VizWiz accuracy per flaw: the scores (key in test_summary, label) and the flags, clean first (baselines.test FLAGS).
VIZWIZ_SCORES = [("vizwiz", "55"), ("vizwiz_200", "200")]
FLAWS = ["BLR", "DRK", "BRT", "FRM", "OBS", "ROT", "OTH"]
FLAG_NAMES = {"BLR": "blur", "DRK": "dark", "BRT": "bright", "FRM": "framing", "OBS": "obstruction",
              "ROT": "rotation", "OTH": "other"}
FLAW_COLS = ["All %", "none %"] + [f"{f} %" for f in FLAWS] + ["unknown %"]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def extra_label(config):
    """'' for runs without extra training sets, else e.g. 'gan_es_v2_pc150_p0 (30,000)'."""
    used = (config or {}).get("extra_used") or {}
    if not used:
        return ""
    names = ", ".join(set_name(c) for c in used)
    return f"{names} ({sum(used.values()):,})" + (" geometric" if config.get("extra_mode") == "geometric" else "")


def model_label(config):
    """The model, and for the MoE which variant (EXPERIMENT_CHOICES.md 13): 'moe' is the default MoE."""
    model = config.get("model", "mobilenet_v3")
    if model == "resnet50_film":
        return "resnet50 + FiLM" + (" (settings dropout)" if config.get("film_settings") == "dropout" else "")
    if model != "moe":
        return model
    if config.get("moe_gates") == "fixed":
        return "moe (fixed gates)"
    extra = {"none": "no settings", "dropout": "settings dropout"}.get(config.get("moe_settings", "kl"))
    parts = [extra] if extra else []
    if config.get("moe_flaw_labels"):
        parts.append("+ flaw labels")
    if config.get("moe_flaw_teacher"):
        parts.append("+ flaw teacher")
    if config.get("moe_flaw_routing", "off") == "hard":
        parts.append("hard flaw routing")
    if config.get("moe_nudge", 0.01) != 0.01:
        parts.append(f"nudge {config['moe_nudge']}")
    if config.get("moe_balance_weight", 0.01) != 0.01:
        parts.append(f"balance {config['moe_balance_weight']}")
    if config.get("moe_warmup_epochs", 0):   # row cfix, EXPERIMENT_CHOICES.md 20
        parts.append(f"warm-up {config['moe_warmup_epochs']}")
    if config.get("moe_shared_head"):
        parts.append("shared head")
    if config.get("moe_importance_weight", 0.0):
        parts.append(f"importance {config['moe_importance_weight']}")
    if config.get("moe_router_noise", 0.0):
        parts.append(f"router noise {config['moe_router_noise']}")
    if config.get("moe_capacity", 0.0):
        parts.append(f"capacity {config['moe_capacity']}")
    return f"moe ({', '.join(parts)})" if parts else "moe"


def data_label(config):
    """The training data, saying which ES photos: runs from before --es-captures had manual only."""
    data = config["train_data"]
    if data == "vizqa":
        return "VizWiz QA only (teacher labels)"
    if data != "tiny+es":
        return data
    es = "manual + auto" if config.get("es_captures", "manual") == "all" else "manual"
    return (f"tiny+es ({es}{', BLV flaws' if config.get('es_flaws', 'none') == 'blv' else ''}"
            f"{', 145 classes: no VizWiz class' if config.get('classes', 'all') == 'no_vizwiz' else ''})")


def experiment_order(exp):
    """'3a' -> (3, 'a'); runs without an experiment go last."""
    digits = "".join(c for c in exp if c.isdigit())
    return (int(digits), exp[len(digits):]) if exp and exp[0].isdigit() and digits else (10 ** 6, exp)


def run_record(folder, results):
    """Everything we know about one run folder, or None if it is not a run."""
    config = read_json(folder / "config.json")
    tests = read_json(folder / "test_summary.json") or {}
    tests.update(read_json(folder / "test_summary_manual.json") or {})
    tests.update(read_json(folder / "test_summary_vizwiz200.json") or {})
    tests.update(read_json(folder / "test_summary_manual_settings.json") or {})
    if folder.name in PRETRAINED:
        model, exp = PRETRAINED[folder.name]
        rec = {"experiment": exp, "model": model, "train_data": "none (pretrained only)", "mode": "-", "extra": "",
               "seed": None}
    elif config is None or "train_data" not in config:
        return None
    else:
        rec = {"experiment": config.get("experiment") or "", "model": model_label(config),
               "train_data": data_label(config), "mode": config.get("mode", "?"), "extra": extra_label(config),
               "seed": config.get("seed", 0)}
    rec["run"] = str(folder.relative_to(results))

    summary = read_json(folder / "summary.json") or {}
    history = read_json(folder / "history.json") or []
    epochs = (config or {}).get("epochs")
    row = summary.get("best_row") or (history[-1] if history else {})
    rec["epochs_done"] = f"{len(history)}/{epochs}" if epochs else ""
    rec["holdout_clean"] = row.get("holdout_clean")
    rec["holdout_damaged"] = row.get("holdout_damaged")
    full = summary.get("es_tune_full") or {}
    rec["es_tune_auto"] = full.get("auto", row.get("es_tune_auto"))
    for key in ["es_tune", "es_test_auto", "vizwiz", "vizwiz_200", "es_test_manual", "es_test_manual_settings"]:
        if key in tests:
            rec[key] = tests[key]["overall"]
            rec[f"n_{key}"] = tests[key]["n_images"]
    for key, _ in VIZWIZ_SCORES:
        if tests.get(key, {}).get("by_flag"):
            rec[f"{key}_by_flag"] = tests[key]["by_flag"]
    if rec.get("es_tune_auto") is None and "es_tune" in tests:  # eval-only rows
        by = tests["es_tune"].get("by_capture", {})
        rec["es_tune_auto"] = by.get("auto")
    return rec


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return ""
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{m:.1f}"
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return f"{m:.1f} ± {sd:.1f}"


def grouped(runs):
    """[(key, runs)]: one group per table row (experiment, model, data, mode, extra), in table order."""
    groups = {}
    for r in runs:
        groups.setdefault((r["experiment"], r["model"], r["train_data"], r["mode"], r["extra"]), []).append(r)

    def order(key):
        exp, model, data, mode, extra = key
        d = 0 if data.startswith("none") else 1 if data.startswith("tiny+es") else 2
        return experiment_order(exp), d, model, data, extra, MODE_ORDER.index(mode) if mode in MODE_ORDER else 99

    return [(key, groups[key]) for key in sorted(groups, key=order)]


def key_cells(key, rs):
    seeds = sorted(r["seed"] for r in rs if r["seed"] is not None)
    return {"Experiment": key[0] or "-", "Model": key[1], "Training data": key[2], "Mode": key[3],
            "Extra": key[4] or "-", "Seeds": ",".join(map(str, seeds)) if seeds else "-"}


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def flaw_table(runs):
    """VizWiz accuracy per flaw: one line per table row and score (55 / 200 classes) that has by_flag.
    Returns (lines, n_images per flag from the largest test)."""
    lines, sizes, biggest = [], {}, 0
    for key, rs in grouped(runs):
        for score, classes in VIZWIZ_SCORES:
            have = [r for r in rs if r.get(f"{score}_by_flag")]
            if not have:
                continue
            for r in have:
                if r.get(f"n_{score}", 0) > biggest:
                    biggest = r[f"n_{score}"]
                    sizes = {f: v["n_images"] for f, v in r[f"{score}_by_flag"].items()}

            def acc(flag, have=have, score=score):
                return [r[f"{score}_by_flag"].get(flag, {}).get("accuracy") for r in have]

            clean = mean(acc("none"))
            line = {**key_cells(key, have), "Classes": classes,
                    "All %": mean_std([r.get(score) for r in have]), "none %": mean_std(acc("none")),
                    "unknown %": mean_std(acc("unknown"))}
            drops = {}
            for f in FLAWS:
                m = mean(acc(f))
                line[f"{f} %"] = mean_std(acc(f))
                if m is not None and clean is not None:
                    drops[f] = m - clean
                    line[f"{f} drop"] = round(drops[f], 2)
                    line[f"{f} %"] += f" ({drops[f]:+.1f})".replace("-", "−")
                else:
                    line[f"{f} drop"] = ""
            worst = min(drops, key=drops.get) if drops else None
            line["Hurts most"] = f"{worst} {FLAG_NAMES[worst]}" if worst and drops[worst] < 0 else "-"
            lines.append(line)
    return lines, sizes


def collect(results):
    folders = [f for f in sorted(results.iterdir()) if f.is_dir()] if results.exists() else []
    runs = [r for f in folders if not f.name.startswith("smoke")
            for r in [run_record(f, results)] if r is not None]

    table = []
    for key, rs in grouped(runs):
        row = key_cells(key, rs)
        for col, k in METRICS:
            row[col] = mean_std([r.get(k) for r in rs])
        table.append(row)
    return runs, table


def write(runs, table, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = KEY + [c for c, _ in METRICS]
    with open(out / "baseline_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    run_cols = ["run", "experiment", "model", "train_data", "mode", "extra", "seed", "epochs_done"]
    run_cols += [k for _, k in METRICS]
    with open(out / "baseline_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=run_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    sizes = {}
    for r in runs:
        for k in ["es_test_auto", "vizwiz", "es_test_manual"]:
            if r.get(f"n_{k}"):
                sizes[k] = r[f"n_{k}"]
    lines = ["# Baselines", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(KEY) + ["---:"] * (len(cols) - len(KEY))) + "|"]
    for row in table:
        lines.append("| " + " | ".join(row[c] for c in cols) + " |")
    lines += [
        "",
        "Test sizes: ES-test auto-exposure "
        f"{sizes.get('es_test_auto', 10000):,} photos (1,000 scenes, never trained on); "
        f"VizWiz-Classification {sizes.get('vizwiz', 2397):,} photos with at least one of the 55 classes "
        "shared with Tiny-ImageNet (prediction restricted to those 55; right if it matches any label). "
        "VizWiz (200 classes): the same photos, but the prediction may be any of the 200 Tiny classes. "
        f"ES-test manual settings {sizes.get('es_test_manual', 54000):,} photos (same 1,000 test scenes, "
        "54 camera settings each, never trained on). "
        "ES-tune: 200 validation scenes (2,000 auto photos), used to pick the best epoch. "
        "Tiny held-out: 10,000 images (50 per class), clean and with fixed damage. "
        "ES-test manual, with settings: the MoE with its router reading each photo's real camera settings (the "
        "teacher pass): an upper bound, not a result, and never used to pick an epoch or data; every other column "
        "is scored without settings (EXPERIMENT_CHOICES.md 13).",
        "Experiment: the row of the experiment table (EXPERIMENT_CHOICES.md 12); - = a run made outside it. "
        "Values are mean ± standard deviation over seeds when there are several. "
        "Tiny held-out and ES-tune use the best epoch (best ES-tune auto). "
        "Blank cells: not finished yet.",
        "",
    ]
    lines += write_flaws(runs, out)
    (out / "baseline_results.md").write_text("\n".join(lines))


def write_flaws(runs, out):
    """baseline_results_vizwiz_flaws.csv, and the markdown section (empty if no run has VizWiz per flag)."""
    flaws, sizes = flaw_table(runs)
    if not flaws:
        (out / "baseline_results_vizwiz_flaws.csv").unlink(missing_ok=True)   # none left from an older collect
        return []
    cols = KEY + ["Classes"] + FLAW_COLS + ["Hurts most"]
    with open(out / "baseline_results_vizwiz_flaws.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + [f"{fl} drop" for fl in FLAWS])
        w.writeheader()
        w.writerows(flaws)
    n = ", ".join(f"{fl} {FLAG_NAMES.get(fl, fl)} {sizes[fl]:,}" for fl in ["none", *FLAWS, "unknown"]
                  if fl in sizes)
    lines = ["## VizWiz accuracy per flaw", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * (len(KEY) + 1) + ["---:"] * len(FLAW_COLS) + ["---"]) + "|"]
    lines += ["| " + " | ".join(row[c] for c in cols) + " |" for row in flaws]
    lines += ["",
              "Which flaws of photos taken by blind and low-vision people hurt most. Classes: 55 = the VizWiz score "
              "(prediction restricted to the 55 classes shared with Tiny-ImageNet), 200 = any of the 200 Tiny "
              "classes. Each flaw: accuracy on the VizWiz photos carrying that flag (BLR blur, DRK dark, BRT bright, "
              "FRM framing, OBS obstruction, ROT rotation, OTH other), and in brackets the change from the same "
              "row's photos flagged none (no flaw). A photo can carry several flags, so a flaw's photos often have "
              "others too. unknown: photos VizWiz gives no flags for. Hurts most: the flaw with the largest drop. "
              "Mean ± standard deviation over seeds.",
              f"Photos per flag: {n}. Flags with few photos give noisy numbers.",
              ""]
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", help="run folders (default: <data root>/runs/baselines)")
    p.add_argument("--out", help="where the tables go (default: the --runs folder)")
    args = p.parse_args(argv)
    results = runs_dir(args.runs)
    out = Path(args.out) if args.out else results
    runs, table = collect(results)
    if not runs:
        raise SystemExit(f"No runs in {results}: train with python -m baselines.train first.")
    write(runs, table, out)
    print((out / "baseline_results.md").read_text())
    print(f"Saved {out / 'baseline_results.md'}, baseline_results.csv and baseline_runs.csv"
          + (", baseline_results_vizwiz_flaws.csv" if (out / "baseline_results_vizwiz_flaws.csv").exists() else ""))


if __name__ == "__main__":
    main()
