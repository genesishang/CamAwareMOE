"""Compare flaw_check runs of several versions of the flaws, and show the versions side by side.

    python -m baselines.flaw_compare --runs v1=<run> v2=<run> v3=<run> --out <folder> --name flaw_check_compare_val
    python -m baselines.flaw_compare --runs v1=val/v1_{res} v2=val/v2_{res} --res 64 128 ...   # both sizes
    python -m baselines.flaw_compare --picture v1=1 v2=configs/baselines/flaw_model_v2.json v3=... --out <folder>

All runs must be on the same split (flaw_check --split) with the same settings. Writes <out>/<name>.md: per flaw and
version, KID and gap closed (Inception and CLIP features), precision / recall, Wasserstein, CLIP prompt probability,
flaw-classifier AUC on real VizWiz, and the vote each version gets against the one before it (VOTE below), which is
how versions are chosen (on the val split only). With --res, "{res}" in each run folder is replaced by each size in
turn, and the comparison is repeated per size; the first size's votes decide, the others are a check.

The picture (<out>/flaws_versions.png): the same Tiny photos with each version, next to real VizWiz photos with that
flag from the fit split (never val or test photos).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .augment import FLAWS, FlawModel, flawed_photo, load_flaw_model
from .common import runs_dir
from .data import tiny_from_index
from .flaw_check import FLAG_OF, PROMPTS, load_photo

VOTE = """A version B beats A on a flaw when it is closer to real on more of these than it is further on: KID ours ->
real (lower), precision (higher), recall (higher), |CLIP prob ours - real| (lower), Wasserstein (lower; dark, bright,
blur only), classifier AUC real flag vs rest (higher). A tie keeps A. Fixed before any val run was looked at."""


def metrics(r, f):
    """Per flaw: (name, value, lower_is_better) of the numbers VOTE counts."""
    out = [("KID", r["distances"][f]["ours_vs_vizwiz"]["kid"], True),
           ("precision", r["precision_recall"][f]["ours"]["precision"], False),
           ("recall", r["precision_recall"][f]["ours"]["recall"], False)]
    if r.get("clip"):
        c = r["clip"]["matching_prompt"][f]
        out.append(("CLIP gap", abs(c["ours"] - c["vizwiz"]), True))
    if f in r["wasserstein"]:
        out.append(("Wasserstein", r["wasserstein"][f]["ours_vs_vizwiz"], True))
    out.append(("classifier AUC", r["classifier"]["per_flaw"][f]["vizwiz_auc_vs_rest"], False))
    return out


def vote(a, b, f):
    """(wins, losses) of report b against report a on flaw f, and whether b is kept (wins > losses)."""
    wins = losses = 0
    for (_, va, low), (_, vb, _) in zip(metrics(a, f), metrics(b, f), strict=True):
        if va is None or vb is None or abs(va - vb) < 1e-9:
            continue
        if (vb < va) == low:
            wins += 1
        else:
            losses += 1
    return wins, losses, wins > losses


def f3(v):
    return "n/a" if v is None else f"{v:.3f}"


def table(title, note, head, rows):
    return ["", f"## {title}", "", note, "", "| " + " | ".join(head) + " |",
            "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|", *rows]


def compare(runs):
    """Markdown comparing flaw_check reports: runs = [(name, report), ...] in version order."""
    names = [n for n, _ in runs]
    first = runs[0][1]
    split = first["args"].get("split", "test")
    for n, r in runs:
        assert r["args"].get("split", "test") == split, f"{n} is on another split"
    res = first["args"].get("res", first["args"].get("size", 64))
    L = [f"# Versions of the flaws compared on the {split} split at {res} px: {', '.join(names)}", "",
         f"All runs: --split {split} --n {first['args']['n']} --n-train {first['args']['n_train']} --epochs "
         f"{first['args']['epochs']}, seed {first['args']['seed']}: the same Tiny photos and the same VizWiz photos.",
         "", VOTE.replace("\n", " ")]

    rows = []
    for f in FLAWS:
        cells = []
        for i in range(1, len(runs)):
            w, lo, keep = vote(runs[i - 1][1], runs[i][1], f)
            cells.append(f"{w}-{lo} {'**keep**' if keep else 'no'}")
        rows.append(f"| {f} | " + " | ".join(cells) + " |")
    L += table("Votes", "Wins-losses of each version against the one before it.",
               ["Flaw"] + [f"{names[i]} vs {names[i - 1]}" for i in range(1, len(runs))], rows)

    rows = []
    for f in FLAWS:
        d0 = first["distances"][f]
        cells = [f"{1000 * r['distances'][f]['ours_vs_vizwiz']['kid']:.1f} ± "
                 f"{1000 * r['distances'][f]['ours_vs_vizwiz']['kid_std']:.1f} "
                 f"({100 * r['distances'][f]['gap_closed_kid']:+.0f}%)" for _, r in runs]
        rows.append(f"| {f} | {r_n(first, f)} | {1000 * d0['tiny_clean_vs_vizwiz']['kid']:.1f} | " + " | ".join(cells)
                    + " |")
    L += table("1. KID ours vs VizWiz with that flag (x 1000, lower = closer; gap closed in brackets)",
               "Gap closed = share of the clean-Tiny-to-real distance the flaw removes. ± = spread over half-size "
               "subsets: smaller differences are noise.", ["Flaw", "real n", "Tiny clean"] + names, rows)

    if all(r.get("distances_clip") for _, r in runs):
        rows = []
        for f in FLAWS:
            d0 = first["distances_clip"][f]
            cells = [f"{1000 * r['distances_clip'][f]['ours_vs_vizwiz']['kid']:.1f} "
                     f"({100 * r['distances_clip'][f]['gap_closed_kid']:+.0f}%)" for _, r in runs]
            rows.append(f"| {f} | {r_n(first, f)} | {1000 * d0['tiny_clean_vs_vizwiz']['kid']:.1f} | "
                        + " | ".join(cells) + " |")
        L += table("1b. KID on CLIP image features, ours vs VizWiz with that flag (x 1000; gap closed in brackets)",
                   "CLIP ViT-B-32 (openai) image features: less tied to ImageNet's classes than Inception's. Shown, "
                   "not voted on (the vote was fixed before this measure was added).",
                   ["Flaw", "real n", "Tiny clean"] + names, rows)

    rows = []
    for f in FLAWS:
        p = [r["precision_recall"][f]["ours"] for _, r in runs]
        t = first["precision_recall"][f]["tiny_clean"]
        rows.append(f"| {f} | {p[0]['n']} | {f3(t['precision'])} | " + " | ".join(f3(x["precision"]) for x in p)
                    + f" | {f3(t['recall'])} | " + " | ".join(f3(x["recall"]) for x in p) + " |")
    L += table("2. Precision and recall (k=3, Inception features; higher = better)",
               "Precision: share of ours that look like plausible real flawed photos. Recall: share of the real "
               "variety ours cover.", ["Flaw", "n", "Precision Tiny clean"] + [f"Precision {n}" for n in names]
               + ["Recall Tiny clean"] + [f"Recall {n}" for n in names], rows)

    rows = []
    for f, w in first["wasserstein"].items():
        rows.append(f"| {f} | {w['stat'].replace('_', ' ')} | {w['tiny_clean_vs_vizwiz']:.3f} | "
                    + " | ".join(f"{r['wasserstein'][f]['ours_vs_vizwiz']:.3f}" for _, r in runs) + " |")
    L += table("3. Wasserstein distance to VizWiz with that flag (lower = closer)",
               "Brightness: mean luminance (0-1); log sharpness: log10 variance of the Laplacian.",
               ["Flaw", "Statistic", "Tiny clean"] + names, rows)
    rows = []
    for f in FLAWS:
        m = first["medians"][f"vizwiz {f}"]
        rows.append(f"| {f} | {m['brightness']:.3f} | " + " | ".join(
            f"{r['medians'][f'ours {f}']['brightness']:.3f}" for _, r in runs) + f" | {m['log_sharpness']:.2f} | "
            + " | ".join(f"{r['medians'][f'ours {f}']['log_sharpness']:.2f}" for _, r in runs) + " |")
    L += table("Medians", "Real = VizWiz photos with that flag.",
               ["Flaw", "Brightness real"] + names + ["Log sharpness real"] + names, rows)

    if all(r.get("clip") for _, r in runs):
        rows = []
        for f in FLAWS:
            c0 = first["clip"]["matching_prompt"][f]
            rows.append(f"| {f} | \"{PROMPTS[f]}\" | {f3(c0['vizwiz'])} | {f3(c0['tiny_clean'])} | "
                        + " | ".join(f3(r["clip"]["matching_prompt"][f]["ours"]) for _, r in runs) + " |")
        L += table("4. CLIP (ViT-B-32): mean probability of the flaw's own prompt",
                   "Softmax over seven prompts. Closer to the real value is better (higher is not).",
                   ["Flaw", "Prompt", "Real VizWiz", "Tiny clean"] + names, rows)

    rows = []
    for f in FLAWS:
        c = [r["classifier"]["per_flaw"][f] for _, r in runs]
        rows.append(f"| {f} | {c[0]['n_vizwiz_positive']} | " + " | ".join(f3(x["ours_held_out_auc"]) for x in c)
                    + " | " + " | ".join(f3(x["vizwiz_auc_vs_rest"]) for x in c) + " | "
                    + " | ".join(f3(x["vizwiz_auc_vs_clean"]) for x in c) + " |")
    L += table("5. Flaw classifier trained only on our photos: AUC (higher = better; 0.5 = chance)",
               f"A small CNN, {first['classifier']['n_train']} of our photos, {first['classifier']['epochs']} epochs. "
               "Held out = our own photos; vs rest / vs clean = real VizWiz photos with the flag against all others "
               "/ against clean ones.",
               ["Flaw", "real with flag"] + [f"held out {n}" for n in names] + [f"vs rest {n}" for n in names]
               + [f"vs clean {n}" for n in names], rows)
    return "\n".join(L) + "\n"


def r_n(r, f):
    return r["sizes"][f"vizwiz {f}"]


def fit_examples(flaw, k, size, seed):
    """k real VizWiz photos with this flag from the fit split (never val or test)."""
    from .flaw_split import split_rows
    rows = [r for r in split_rows("fit") if FLAG_OF[flaw] in r["flags"].split("|")]
    pick = np.random.default_rng(seed).choice(len(rows), min(k, len(rows)), replace=False)
    return [load_photo(rows[i]["path"], size) for i in sorted(pick)]


def side_by_side(path, models, k=6, size=64, zoom=2, seed=1, flaws=FLAWS):
    """Rows: flaws. Groups: each (name, FlawModel) in models on the same Tiny photos with the same randomness, then
    real VizWiz photos with that flag from the fit split."""
    train, _ = tiny_from_index()
    pick = np.random.default_rng(seed).choice(len(train), k, replace=False)
    tiny = [Image.open(train[i][0]).convert("RGB").resize((size, size)) for i in pick]
    t, pad, gap, left, top = size * zoom, 3, 14, 80, 20
    group = k * (t + pad)
    groups = len(models) + 1
    canvas = Image.new("RGB", (left + groups * group + (groups - 1) * gap, top + (len(flaws) + 1) * (t + pad)),
                       "white")
    d = ImageDraw.Draw(canvas)
    for g, name in enumerate([n for n, _ in models] + ["real VizWiz (fit split)"]):
        d.text((left + g * (group + gap), 4), name, fill="black")

    def put(img, r, g, j):
        canvas.paste(Image.fromarray(np.asarray(img)).resize((t, t), Image.NEAREST),
                     (left + g * (group + gap) + j * (t + pad), top + r * (t + pad)))
    d.text((6, top + t // 2 - 6), "clean", fill="black")
    for j, img in enumerate(tiny):
        for g in range(len(models)):
            put(img, 0, g, j)
    for r, flaw in enumerate(flaws, start=1):
        d.text((6, top + r * (t + pad) + t // 2 - 6), flaw, fill="black")
        for j, img in enumerate(tiny):
            for g, (_, fm) in enumerate(models):
                rng = np.random.default_rng([seed, r, j])
                put(flawed_photo(img, flaw, rng, fm)[0].convert("RGB"), r, g, j)
        for j, img in enumerate(fit_examples(flaw, k, size, seed)):
            put(img, r, len(models), j)
    canvas.save(path)


def model_from(spec):
    """'1' -> version 1; anything else is a flaw model JSON."""
    return FlawModel(version=1) if spec == "1" else load_flaw_model(spec)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[], help="name=flaw_check run folder, in version order")
    p.add_argument("--picture", nargs="*", default=[], help="name=1 or name=<flaw model json>, for the picture")
    p.add_argument("--name", default="flaw_check_compare", help="file name of the comparison (.md)")
    p.add_argument("--res", nargs="*", type=int, default=[],
                   help="sizes: each run folder's {res} is replaced by each in turn (flaw_check --res)")
    p.add_argument("--out", help="folder (default: <data root>/runs/baselines)")
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else runs_dir()
    out.mkdir(parents=True, exist_ok=True)
    if args.runs:
        parts = []
        for res in args.res or [None]:
            runs = [(s.split("=", 1)[0],
                     json.loads((Path(s.split("=", 1)[1].replace("{res}", str(res))) / "flaw_check.json").read_text()))
                    for s in args.runs]
            parts.append(compare(runs))
        (out / f"{args.name}.md").write_text("\n\n".join(parts))
        print((out / f"{args.name}.md").read_text())
    if args.picture:
        models = [(s.split("=", 1)[0], model_from(s.split("=", 1)[1])) for s in args.picture]
        side_by_side(out / "flaws_versions.png", models)
        print(f"Wrote {out / 'flaws_versions.png'}")


if __name__ == "__main__":
    main()
