"""Score generated images with CLIP, keep the best per class, move the rest to rejected/.

An image is eligible if its true class ranks in the top-k of all 200 classes (CLIP
zero-shot, using the hand-written clip_label of each class). Within a class, eligible
images are taken in order of true-class score, skipping near-duplicates (image-embedding
cosine above the threshold), until kept_per_class is reached.

Idempotent: it re-scores everything in images/ and rejected/ (embeddings are cached) and
moves files to match the latest decision, so it can be re-run any time, including mid-run.
Images added by a top-up (generation.topup, listed in manifest_topup.jsonl) are included.

    python -m generation.filter --pilot --no-move    # report pass rates only
    python -m generation.filter                       # full run: decide and move files
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from camawaremoe.classes import load_classes
from camawaremoe.utils.io import read_jsonl, write_jsonl

from .common import load_generation_config, locate, run_dir

TEMPLATES = ["a photo of a {}.", "a phone photo of a {}.", "a close-up photo of a {}."]


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(fcfg, device):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        fcfg["clip_model"], pretrained=fcfg["clip_pretrained"], device=device
    )
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(fcfg["clip_model"])


def text_embeddings(model, tokenizer, classes, device):
    import torch
    with torch.no_grad():
        per_template = []
        for t in TEMPLATES:
            tokens = tokenizer([t.format(c["clip_label"]) for c in classes]).to(device)
            e = model.encode_text(tokens).float()
            per_template.append(e / e.norm(dim=-1, keepdim=True))
        e = torch.stack(per_template).mean(0)
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def image_embeddings(model, preprocess, paths, fcfg, device):
    import torch
    from PIL import Image

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return preprocess(Image.open(paths[i]).convert("RGB"))

    loader = torch.utils.data.DataLoader(
        DS(), batch_size=fcfg["batch_size"], num_workers=fcfg["num_workers"] if device == "cuda" else 0
    )
    out = []
    # Live bar on a terminal; when piped (no TTY), print a line every ~10% instead.
    interactive = sys.stderr.isatty()
    every = max(1, len(loader) // 10)
    with torch.no_grad(), tqdm(total=len(paths), desc="CLIP embedding", unit="img",
                               dynamic_ncols=True, disable=not interactive) as bar:
        for n, batch in enumerate(loader):
            e = model.encode_image(batch.to(device)).float()
            out.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
            bar.update(len(batch))
            if not interactive and (n % every == 0 or n == len(loader) - 1):
                print(f"  embedded {min((n + 1) * fcfg['batch_size'], len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def cached_embeddings(out, rows_found, fcfg, device):
    """Image embeddings for rows_found, computing only those not in the on-disk cache."""
    cache_path = out / "clip_cache.npz"
    key = f"{fcfg['clip_model']}/{fcfg['clip_pretrained']}"
    cache = {}
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if str(z["key"]) == key:
            cache = dict(zip(z["ids"].tolist(), z["emb"], strict=True))
    missing = [(r, p) for r, p in rows_found if r["id"] not in cache]
    model, preprocess, tokenizer = load_clip(fcfg, device)  # also needed for text embeddings
    if missing:
        print(f"Embedding {len(missing)} new images ({len(cache)} cached) on {device} ...")
        emb = image_embeddings(model, preprocess, [p for _, p in missing], fcfg, device)
        cache.update(zip([r["id"] for r, _ in missing], emb, strict=True))
        ids = list(cache)
        tmp = cache_path.with_suffix(".tmp.npz")
        np.savez(tmp, key=key, ids=np.array(ids), emb=np.stack([cache[i] for i in ids]).astype(np.float16))
        os.replace(tmp, cache_path)
    return np.stack([cache[r["id"]] for r, _ in rows_found]).astype(np.float32), model, tokenizer


def select(rows, emb, text, class_pos, top_k, threshold, quota):
    """Return {id: (kept, reason, score, rank)}."""
    sims = emb @ text.T
    decisions = {}
    by_class = defaultdict(list)
    for i, r in enumerate(rows):
        true = class_pos[r["imagenet_idx"]]
        score = float(sims[i, true])
        rank = int((sims[i] > sims[i, true]).sum()) + 1
        by_class[r["imagenet_idx"]].append((i, score, rank))
    for items in by_class.values():
        kept_vecs = []
        for i, score, rank in sorted(items, key=lambda x: -x[1]):
            rid = rows[i]["id"]
            if rank > top_k:
                decisions[rid] = (False, f"rank {rank} > top-{top_k}", score, rank)
            elif kept_vecs and float(np.max(np.stack(kept_vecs) @ emb[i])) > threshold:
                decisions[rid] = (False, "near-duplicate", score, rank)
            elif len(kept_vecs) >= quota:
                decisions[rid] = (False, "surplus (class quota reached)", score, rank)
            else:
                kept_vecs.append(emb[i])
                decisions[rid] = (True, None, score, rank)
    return decisions


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell_i2i.yaml)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--no-move", action="store_true", help="score and report only; don't move files")
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    fcfg = cfg["filter"]
    out = run_dir(cfg, args.pilot)
    manifest = read_jsonl(out / "manifest.jsonl")
    if not manifest:
        sys.exit(f"No manifest at {out / 'manifest.jsonl'}")
    manifest += read_jsonl(out / "manifest_topup.jsonl")   # images added by generation.topup

    found = [(r, path) for r in manifest for _, path in [locate(out, r)] if path is not None]
    if not found:
        sys.exit("No generated images found yet.")
    print(f"{len(found)}/{len(manifest)} manifest images exist.")

    classes = load_classes()
    class_pos = {c["imagenet_idx"]: i for i, c in enumerate(classes)}
    device = pick_device()
    emb, model, tokenizer = cached_embeddings(out, found, fcfg, device)
    text = text_embeddings(model, tokenizer, classes, device)

    quota = cfg["pilot"]["per_class"] if args.pilot else cfg["kept_per_class"]
    rows_found = [r for r, _ in found]
    decisions = select(rows_found, emb, text, class_pos, fcfg["top_k"], fcfg["dedupe_threshold"], quota)

    # Move files to match decisions and build the metadata file.
    gen_secs = {g["id"]: g["seconds"] for g in read_jsonl(out / "generation_log.jsonl")}
    meta = []
    for r, path in found:
        kept, reason, score, rank = decisions[r["id"]]
        rel = Path(r["image_path"])
        dest = out / rel if kept else out / "rejected" / Path(*rel.parts[1:])
        if not args.no_move and path != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, dest)
            path = dest
        meta.append({**r, "file": str(path.relative_to(out)), "generation_seconds": gen_secs.get(r["id"]),
                     "clip_score": round(score, 4), "clip_rank": rank, "kept": kept, "reject_reason": reason})
    if not args.no_move:
        write_jsonl(out / "metadata.jsonl", meta)

    # Per-class report.
    stats = defaultdict(lambda: {"generated": 0, "kept": 0, "low_rank": 0, "duplicate": 0})
    for m in meta:
        s = stats[m["class"]]
        s["generated"] += 1
        s["kept"] += m["kept"]
        s["low_rank"] += bool(m["reject_reason"] and m["reject_reason"].startswith("rank"))
        s["duplicate"] += m["reject_reason"] == "near-duplicate"
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "generated", "kept", "rejected_low_rank", "rejected_duplicate", "pass_rate"])
        for name, s in sorted(stats.items()):
            w.writerow([name, s["generated"], s["kept"], s["low_rank"], s["duplicate"],
                        round(1 - s["low_rank"] / s["generated"], 3)])

    total = sum(s["generated"] for s in stats.values())
    passed = total - sum(s["low_rank"] for s in stats.values())
    print(f"\nCLIP top-{fcfg['top_k']} pass rate: {passed}/{total} = {passed / total:.1%}")
    print(f"Kept: {sum(s['kept'] for s in stats.values())}  "
          f"(near-duplicates: {sum(s['duplicate'] for s in stats.values())})")
    worst = sorted(stats.items(), key=lambda kv: (kv[1]["generated"] - kv[1]["low_rank"]) / kv[1]["generated"])
    print("Lowest pass rates:")
    for name, s in worst[:10]:
        print(f"  {name:22s} {1 - s['low_rank'] / s['generated']:.0%}  ({s['kept']} kept / {s['generated']})")
    short = [(n, s["kept"]) for n, s in stats.items() if s["kept"] < quota]
    if short and not args.pilot:
        print(f"\n{len(short)} classes below {quota} kept images: " + ", ".join(f"{n} ({k})" for n, k in short))
    print(f"\nWrote {out / 'counts.csv'}" + ("" if args.no_move else f" and {out / 'metadata.jsonl'}"))


if __name__ == "__main__":
    main()
