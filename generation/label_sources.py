"""Guess which of our 200 classes each img2img source photo shows, and count photos per class.

VizWiz train/val photos have no class labels, so img2img currently pairs each source with a random
class. To redraw a photo as its own class instead, we first need that class. This scores every
prepared source (sources.jsonl, from the sources step) against our 200 classes with CLIP zero-shot,
the same model and class prompts as the filter step, and turns the scores into probabilities.

Many VizWiz photos show none of our classes (a page of text, a screen, a blur), yet CLIP still
picks one, so only confident guesses should be trusted. The report shows, for several confidence
cut-offs, how many photos pass and how many classes get enough of them; classes that don't get
enough are the ones text-to-image has to fill.

Writes, next to sources.jsonl:
    source_labels.jsonl   per photo: best class, its probability, the runner-up and its probability
    source_class_counts.csv   per class: photos at or above each cut-off
    source_labels_sheet.jpg   a few confident photos per class, to check the guesses by eye

Nothing else is changed: manifests keep reading sources.jsonl. Image embeddings are cached in
clip_cache.npz, so a re-run (e.g. with other cut-offs) only redoes the counting.

    python -m generation.label_sources --config configs/generate/schnell_i2i.yaml
"""

import argparse
import csv
import sys

import numpy as np

from camawaremoe.classes import load_classes
from camawaremoe.utils.io import read_jsonl, write_jsonl

from .common import load_generation_config, sources_dir

LOGIT_SCALE = 100.0  # CLIP's own temperature: probabilities = softmax(100 x cosine similarity)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
MINIMUMS = (10, 50, 100)


def probabilities(emb, text):
    """Softmax over classes of CLIP similarities: one row per image, one column per class."""
    logits = LOGIT_SCALE * (emb @ text.T)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def label_rows(rows, probs, classes):
    """Per source: its best and second-best class with their probabilities."""
    order = np.argsort(-probs, axis=1)[:, :2]
    out = []
    for r, p, (a, b) in zip(rows, probs, order, strict=True):
        out.append({"id": r["id"], "file": r["file"], "split": r["split"],
                    "class": classes[a]["name"], "imagenet_idx": classes[a]["imagenet_idx"],
                    "prob": round(float(p[a]), 4),
                    "second_class": classes[b]["name"], "second_prob": round(float(p[b]), 4)})
    return out


def class_counts(labels, classes, thresholds=THRESHOLDS):
    """{class name: [photos with prob >= t for t in thresholds]}, every class listed (0 if none)."""
    counts = {c["name"]: [0] * len(thresholds) for c in classes}
    for lab in labels:
        for i, t in enumerate(thresholds):
            counts[lab["class"]][i] += lab["prob"] >= t
    return counts


def summary(labels, counts, thresholds=THRESHOLDS, minimums=MINIMUMS):
    """Lines of the printed report."""
    n = len(labels)
    lines = [f"{n} source photos scored against {len(counts)} classes.", "",
             f"{'':22s}classes with at least N confident photos",
             f"{'cut-off':>7s}  {'photos kept':>13s}" + "".join(f"{f'N={m}':>7s}" for m in minimums) + f"{'none':>7s}"]
    for i, t in enumerate(thresholds):
        kept = sum(lab["prob"] >= t for lab in labels)
        with_min = [sum(c[i] >= m for c in counts.values()) for m in minimums]
        none = sum(c[i] == 0 for c in counts.values())
        share = f"({kept / max(n, 1):.0%})"
        lines.append(f"{t:>7g}  {kept:>6d} {share:>6s}" + "".join(f"{w:>7d}" for w in with_min) + f"{none:>7d}")
    return lines


def contact_sheet(labels, folder, threshold, per_class, thumb=128):
    """One row per class that has confident photos, most confident first; None if there are none."""
    from PIL import Image, ImageDraw, ImageFont

    rows = {}
    for lab in sorted(labels, key=lambda x: -x["prob"]):
        if lab["prob"] >= threshold and len(rows.setdefault(lab["class"], [])) < per_class:
            rows[lab["class"]].append(lab)
    rows = {k: v for k, v in sorted(rows.items(), key=lambda kv: -len(kv[1])) if v}
    if not rows:
        return None
    font = ImageFont.load_default(size=12)
    label_w, cap = 170, 16
    sheet = Image.new("RGB", (label_w + thumb * per_class, (thumb + cap) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for y, (name, items) in enumerate(rows.items()):
        y0 = y * (thumb + cap)
        draw.text((6, y0 + thumb // 2), name, fill="black", font=font)
        for x, lab in enumerate(items):
            tile = Image.open(folder / lab["file"]).convert("RGB").resize((thumb, thumb))
            sheet.paste(tile, (label_w + x * thumb, y0))
            draw.text((label_w + x * thumb + 3, y0 + thumb + 1), f"{lab['prob']:.2f}", fill="black", font=font)
    return sheet


def main():
    from .filter import cached_embeddings, pick_device, text_embeddings

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/generate/schnell_i2i.yaml",
                   help="img2img config whose sources to label (default: configs/generate/schnell_i2i.yaml)")
    p.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS),
                   help="confidence cut-offs to report")
    p.add_argument("--sheet-threshold", type=float, default=0.5, help="cut-off for photos on the contact sheet")
    p.add_argument("--per-class", type=int, default=8, help="photos per class on the contact sheet")
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    folder = sources_dir(cfg)
    rows = read_jsonl(folder / "sources.jsonl")
    if not rows:
        sys.exit(f"No sources at {folder / 'sources.jsonl'}: prepare them first "
                 f"(python -m generation.sources --config {args.config}).")
    found = [(r, folder / r["file"]) for r in rows]
    missing = [r["file"] for r, path in found if not path.exists()]
    if missing:
        sys.exit(f"{len(missing)} source images are missing from {folder}, e.g. {missing[0]}. Re-run the sources step.")

    classes = load_classes()
    device = pick_device()
    emb, model, tokenizer = cached_embeddings(folder, found, cfg["filter"], device)
    text = text_embeddings(model, tokenizer, classes, device)
    labels = label_rows(rows, probabilities(emb, text), classes)
    counts = class_counts(labels, classes, args.thresholds)

    write_jsonl(folder / "source_labels.jsonl", labels)
    with open(folder / "source_class_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", *[f"photos_prob_ge_{t:g}" for t in args.thresholds]])
        for name, c in sorted(counts.items(), key=lambda kv: (-kv[1][0], kv[0])):
            w.writerow([name, *c])

    print("\n".join(summary(labels, counts, args.thresholds)))
    i = args.thresholds.index(args.sheet_threshold) if args.sheet_threshold in args.thresholds else 0
    ranked = sorted(counts.items(), key=lambda kv: -kv[1][i])
    print(f"\nMost photos at cut-off {args.thresholds[i]:g}: " + ", ".join(f"{n} ({c[i]})" for n, c in ranked[:10]))
    print("Fewest: " + ", ".join(f"{n} ({c[i]})" for n, c in ranked[-10:]))

    sheet = contact_sheet(labels, folder, args.sheet_threshold, args.per_class)
    if sheet is not None:
        sheet.save(folder / "source_labels_sheet.jpg", quality=88)
    print(f"\nWrote {folder / 'source_labels.jsonl'}, {folder / 'source_class_counts.csv'}"
          + (f" and {folder / 'source_labels_sheet.jpg'}" if sheet is not None else ""))


if __name__ == "__main__":
    main()
