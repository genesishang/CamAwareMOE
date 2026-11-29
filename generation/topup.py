"""Top up a finished, filtered run to a target number of images per class, in place.

Reads the run's counts.csv, generates more images for every class below the target, scores them
with the same CLIP check as the filter, adds the best ones to the run's images/ folder, and
deletes the rest:

    python -m generation.topup --config configs/generate/schnell_i2i.yaml --target 300
    python -m generation.topup --config ... --target 300 --dry-run          # just show the plan
    python -m generation.topup --config ... --strengths 0.65 0.8            # img2img: these strengths only

Steps, all in a temporary folder <run>/topup/ until the end:
  1. plan     per class, (target - kept) / pass_rate x margin images, with new ids (<idx>_t<round>_<k>)
              and seeds, the run's prompts and settings. Saved as topup/manifest.jsonl.
  2. generate into topup/images/. Resumable: re-running continues where it stopped.
  3. score    CLIP, as the filter: the true class must be in the top-k of all 200 classes, and an image
              may not be a near-duplicate of the class's kept images (old or new). The best are taken
              until the class has `target` images.
  4. merge    move them into <run>/images/; add their rows to metadata.jsonl (what training reads) and
              manifest_topup.jsonl (so a later filter re-run still sees them); rewrite counts.csv;
              append a line to topup_log.jsonl (round, date, target, counts).
  5. clean up delete <run>/topup/, including every image that didn't make it.

Meant for before any experiment trains on the run (a top-up changes the dataset in place; see
EXPERIMENT_CHOICES.md). A run's own manifest.jsonl is never changed, so Full run still resumes.
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np

from camawaremoe.classes import load_classes
from camawaremoe.utils.io import read_jsonl, write_jsonl

from .common import is_img2img, load_generation_config, run_dir
from .manifest import PROMPT_BUILDERS, SourceDealer, make_row
from .sources import load_sources

STAGING = "topup"
COUNT_FIELDS = ("generated", "kept", "rejected_low_rank", "rejected_duplicate")
MIN_PASS_RATE = 0.05   # a class that almost never passed still gets a bounded number of images


# --- 1. plan ----------------------------------------------------------------------------------

def read_counts(out):
    """{class name: (kept, pass_rate)} from the run's counts.csv."""
    path = out / "counts.csv"
    if not path.exists():
        sys.exit(f"No {path}: run the filter (Filter → apply) on this run first.")
    with open(path, newline="") as f:
        return {r["class"]: (int(r["kept"]), float(r["pass_rate"])) for r in csv.DictReader(f)}


def plan(cfg, counts, target, round_no, margin=1.15, strengths=None):
    """(rows to generate, {class: images still needed}). Classes interleaved like a manifest."""
    classes = [c for c in load_classes() if c["name"] in counts]
    needed, per_class = {}, {}
    for c in classes:
        kept, pass_rate = counts[c["name"]]
        if kept < target:
            needed[c["name"]] = target - kept
            per_class[c["name"]] = math.ceil((target - kept) / max(pass_rate, MIN_PASS_RATE) * margin)
    build_prompt = PROMPT_BUILDERS[cfg.get("prompt_version", 1)]
    deal = SourceDealer(load_sources(cfg), f"{cfg['seed']}:topup{round_no}") if is_img2img(cfg) else None
    todo = [c for c in classes if c["name"] in per_class]
    rows, n = [], 0
    for k in range(max(per_class.values(), default=0)):
        for c in todo:
            if k < per_class[c["name"]]:
                src = deal(n) if deal else None
                n += 1
                row = make_row(cfg, c, f"{cfg['seed']}:topup{round_no}:{c['imagenet_idx']}:{k}",
                               f"{c['imagenet_idx']:03d}_t{round_no}_{k:04d}", build_prompt, src, strengths)
                rows.append({**row, "topup": round_no})
    return rows, needed


# --- 2. generate ------------------------------------------------------------------------------

def where(out, staging, row):
    """The row's image, wherever it is: the staging folder, or already merged into the run."""
    for base in (staging, out):
        path = base / row["image_path"]
        if path.exists():
            return path
    return None


def generate_images(cfg, todo, staging):
    """Render the rows with FLUX into the staging folder (the same code as generation.generate)."""
    import torch

    from .generate import Progress, generate_all, load_pipeline, log, resolve_model_sha, setup_logging

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available. This script is meant for the RTX 5090 machine.")
    setup_logging(staging)
    model_sha = resolve_model_sha(cfg)
    log.info(f"Top-up: generating {len(todo)} images with {cfg['model_id']} ...")
    pipe = load_pipeline(cfg, model_sha)
    progress = Progress(len(todo), staging, log)
    try:
        generate_all(pipe, todo, staging, cfg, progress)
    except KeyboardInterrupt:
        progress.close("stopped")
        sys.exit("Stopped. Re-run the same command to resume the top-up.")
    progress.close("finished")
    del pipe
    torch.cuda.empty_cache()   # CLIP comes next


# --- 3. score ---------------------------------------------------------------------------------

def clip_scores(cfg, out, rows_with_paths):
    """(image embeddings for rows_with_paths, text embeddings of the 200 classes), via the filter's
    code and its embedding cache in the run folder."""
    from .filter import cached_embeddings, pick_device, text_embeddings

    device = pick_device()
    emb, model, tokenizer = cached_embeddings(out, rows_with_paths, cfg["filter"], device)
    return emb, text_embeddings(model, tokenizer, load_classes(), device)


def select_topup(cands, cand_emb, kept_emb, text, class_pos, top_k, threshold, needed):
    """{id: (kept, reason, score, rank)} for the candidates. Per class, take the best-scoring
    candidates whose true class is in the top-k and that aren't near-duplicates of the class's kept
    images (kept_emb: {imagenet_idx: [embeddings]}, existing ones plus those taken here), until
    `needed` (by class name) are taken."""
    sims = cand_emb @ text.T
    by_class = defaultdict(list)
    for i, r in enumerate(cands):
        true = class_pos[r["imagenet_idx"]]
        by_class[r["imagenet_idx"]].append((i, float(sims[i, true]), int((sims[i] > sims[i, true]).sum()) + 1))
    decisions = {}
    for idx, items in by_class.items():
        kept_vecs = list(kept_emb.get(idx, []))
        taken, want = 0, needed.get(cands[items[0][0]]["class"], 0)
        for i, score, rank in sorted(items, key=lambda x: -x[1]):
            rid = cands[i]["id"]
            if rank > top_k:
                decisions[rid] = (False, f"rank {rank} > top-{top_k}", score, rank)
            elif kept_vecs and float(np.max(np.stack(kept_vecs) @ cand_emb[i])) > threshold:
                decisions[rid] = (False, "near-duplicate", score, rank)
            elif taken >= want:
                decisions[rid] = (False, "surplus (class quota reached)", score, rank)
            else:
                kept_vecs.append(cand_emb[i])
                taken += 1
                decisions[rid] = (True, None, score, rank)
    return decisions


# --- 4. merge ---------------------------------------------------------------------------------

def write_atomic(path, rows):
    tmp = path.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def merge(out, staging, rows, decisions, round_no, target, log=print):
    """Move the taken images into the run and record them. Safe to re-run after a crash: images
    already moved are found in the run, and rows already recorded are replaced, not duplicated."""
    gen_secs = {g["id"]: g["seconds"] for g in read_jsonl(staging / "generation_log.jsonl")}
    added = []
    for r in rows:
        kept, reason, score, rank = decisions[r["id"]]
        if not kept:
            continue
        src, dest = where(out, staging, r), out / r["image_path"]
        if src != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)
        added.append({**r, "file": r["image_path"], "generation_seconds": gen_secs.get(r["id"]),
                      "clip_score": round(score, 4), "clip_rank": rank, "kept": True, "reject_reason": None})
    new_ids = {a["id"] for a in added}
    meta = [m for m in read_jsonl(out / "metadata.jsonl") if m["id"] not in new_ids]
    write_atomic(out / "metadata.jsonl", meta + added)
    manifest_topup = out / "manifest_topup.jsonl"
    old = [m for m in read_jsonl(manifest_topup) if m["id"] not in new_ids]
    write_atomic(manifest_topup, old + [{k: v for k, v in a.items() if k in rows[0]} for a in added])

    # counts.csv: add this round's generated / kept / rejected to each class.
    stats = {}
    with open(out / "counts.csv", newline="") as f:
        for row in csv.DictReader(f):
            stats[row["class"]] = {k: int(row[k]) for k in COUNT_FIELDS}
    per_class = defaultdict(lambda: dict.fromkeys(COUNT_FIELDS, 0))
    for r in rows:
        kept, reason, _, _ = decisions[r["id"]]
        s = per_class[r["class"]]
        s["generated"] += 1
        s["kept"] += kept
        s["rejected_low_rank"] += bool(reason and reason.startswith("rank"))
        s["rejected_duplicate"] += reason == "near-duplicate"
    for name, s in per_class.items():
        for k, v in s.items():
            stats[name][k] += v
    tmp = out / "counts.tmp.csv"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "generated", "kept", "rejected_low_rank", "rejected_duplicate", "pass_rate"])
        for name, s in sorted(stats.items()):
            w.writerow([name, s["generated"], s["kept"], s["rejected_low_rank"], s["rejected_duplicate"],
                        round(1 - s["rejected_low_rank"] / s["generated"], 3)])
    os.replace(tmp, out / "counts.csv")

    entry = {"round": round_no, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "target": target,
             "generated": len(rows), "added": len(added),
             "per_class": {n: {"generated": s["generated"], "added": s["kept"]} for n, s in sorted(per_class.items())}}
    with open(out / "topup_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    short = sorted((n, s["kept"]) for n, s in stats.items() if s["kept"] < target)
    log(f"Added {len(added)} of {len(rows)} generated images. "
        + (f"{len(short)} classes still below {target}: " + ", ".join(f"{n} ({k})" for n, k in short)
           if short else f"Every class now has at least {target}."))
    return added


# --- the whole top-up -------------------------------------------------------------------------

def topup(cfg, target, margin=1.15, strengths=None, dry_run=False, generate=generate_images, score=clip_scores,
          log=print):
    out = run_dir(cfg, pilot=False)
    staging = out / STAGING
    if not (out / "metadata.jsonl").exists():
        sys.exit(f"No {out / 'metadata.jsonl'}: run the filter (Filter → apply) on this run first.")
    round_no = len(read_jsonl(out / "topup_log.jsonl")) + 1
    plan_path = staging / "plan.json"
    if plan_path.exists():   # a top-up that was stopped: carry on with its plan
        saved = json.loads(plan_path.read_text())
        rows, needed = read_jsonl(staging / "manifest.jsonl"), saved["needed"]
        target, round_no = saved["target"], saved["round"]
        log(f"Resuming top-up round {round_no} (target {target}) from {staging}")
    else:
        rows, needed = plan(cfg, read_counts(out), target, round_no, margin, strengths)
        if not rows:
            log(f"Every class already has at least {target} images. Nothing to do.")
            return []
        log(f"Top-up round {round_no}: {len(rows)} images for {len(needed)} classes "
            f"({sum(needed.values())} still needed to reach {target} per class).")
        if dry_run:
            for name in sorted(needed, key=lambda n: -needed[n])[:10]:
                log(f"  {name}: needs {needed[name]}")
            return []
        staging.mkdir(parents=True, exist_ok=True)
        write_jsonl(staging / "manifest.jsonl", rows)
        plan_path.write_text(json.dumps({"round": round_no, "target": target, "needed": needed}))
    if dry_run:
        return []

    todo = [r for r in rows if where(out, staging, r) is None]
    if todo:
        generate(cfg, todo, staging)
    found = [(r, where(out, staging, r)) for r in rows]
    missing = [r["id"] for r, p in found if p is None]
    if missing:
        sys.exit(f"{len(missing)} top-up images weren't generated (e.g. {missing[0]}). Re-run to resume.")

    names = set(needed)
    existing = [(m, out / m["file"]) for m in read_jsonl(out / "metadata.jsonl")
                if m["kept"] and m["class"] in names and not m.get("topup") == round_no]
    emb, text = score(cfg, out, existing + found)
    old_emb, cand_emb = emb[:len(existing)], emb[len(existing):]
    kept_emb = defaultdict(list)
    for (m, _), e in zip(existing, old_emb, strict=True):
        kept_emb[m["imagenet_idx"]].append(e)
    class_pos = {c["imagenet_idx"]: i for i, c in enumerate(load_classes())}
    fcfg = cfg["filter"]
    decisions = select_topup(rows, cand_emb, kept_emb, text, class_pos, fcfg["top_k"], fcfg["dedupe_threshold"],
                             needed)
    added = merge(out, staging, rows, decisions, round_no, target, log)
    shutil.rmtree(staging)
    log(f"Cleaned up {staging} (images that didn't make it are deleted).")
    return added


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the generation config of the run to top up")
    p.add_argument("--target", type=int, help="images wanted per class (default: the config's kept_per_class)")
    p.add_argument("--margin", type=float, default=1.15, help="extra images to generate, for the CLIP rejects")
    p.add_argument("--strengths", type=float, nargs="+",
                   help="img2img: use only these strengths (default: the config's)")
    p.add_argument("--dry-run", action="store_true", help="show the plan; generate nothing")
    args = p.parse_args()
    cfg = load_generation_config(args.config)
    topup(cfg, args.target or cfg["kept_per_class"], args.margin, args.strengths, args.dry_run)


if __name__ == "__main__":
    main()
