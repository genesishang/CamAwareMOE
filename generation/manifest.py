"""Write the full list of images to generate (id, class, prompt, seed, guidance) up front.

Every image is fully specified before any GPU work, so runs are reproducible and resuming
after a crash just means skipping ids whose image file already exists.

    python -m generation.manifest --pilot     # 5 classes x 10 images
    python -m generation.manifest             # all 200 classes

For img2img configs (mode: img2img) each row also gets a source photo and a strength. Sources
are dealt out in shuffled rounds, so every source is used about equally often; run the sources
step first.
"""

import argparse
import math
import random
import sys
from collections import Counter

from camawaremoe.classes import class_dir_name, load_classes
from camawaremoe.utils.io import read_jsonl, write_jsonl

from .common import is_img2img, load_generation_config, run_dir
from .prompts import PROMPT_BUILDERS
from .sources import load_sources


class SourceDealer:
    """Row n gets source perm_r[n % N] in round r = n // N, with a fresh seeded shuffle per round."""

    def __init__(self, sources, seed):
        self.sources, self.seed, self._perms = sources, seed, {}

    def __call__(self, n):
        r, i = divmod(n, len(self.sources))
        if r not in self._perms:
            self._perms[r] = random.Random(f"{self.seed}:sources:{r}").sample(range(len(self.sources)),
                                                                                len(self.sources))
        return self.sources[self._perms[r][i]]


def build_manifest(cfg, pilot):
    classes = load_classes()
    if pilot:
        by_name = {c["name"]: c for c in classes}
        missing = [n for n in cfg["pilot"]["classes"] if n not in by_name]
        if missing:
            sys.exit(f"Pilot classes not in the class table: {missing}")
        classes = [by_name[n] for n in cfg["pilot"]["classes"]]
        per_class = cfg["pilot"]["per_class"]
    else:
        per_class = math.ceil(cfg["kept_per_class"] * cfg["overgenerate_factor"])

    version = cfg.get("prompt_version", 1)  # 1 = original prompts (kept for reproducibility)
    if version not in PROMPT_BUILDERS:
        sys.exit(f"Unknown prompt_version {version}; available: {sorted(PROMPT_BUILDERS)}")
    build_prompt = PROMPT_BUILDERS[version]
    deal = SourceDealer(load_sources(cfg), cfg["seed"]) if is_img2img(cfg) else None
    rows = []
    # Interleave classes (k-major order) so a partially finished run is still balanced.
    for k in range(per_class):
        for ci, cls in enumerate(classes):
            src = deal(k * len(classes) + ci) if deal else None
            # String seeding is deterministic across Python processes and versions.
            rows.append(make_row(cfg, cls, f"{cfg['seed']}:{cls['imagenet_idx']}:{k}",
                                 f"{cls['imagenet_idx']:03d}_{k:04d}", build_prompt, src))
    return rows


def make_row(cfg, cls, seed_key, image_id, build_prompt, src=None, strengths=None):
    """One image's spec. seed_key seeds everything random about it (prompt, seed, guidance,
    strength); src is its img2img source photo (None for text-to-image)."""
    lo, hi = cfg["guidance_range"]
    rng = random.Random(seed_key)
    prompt, parts = build_prompt(cls, rng)
    row = {
        "id": image_id,
        "class": cls["name"],
        "imagenet_idx": cls["imagenet_idx"],
        "wordnet_id": cls["wordnet_id"],
        "prompt": prompt,
        "prompt_parts": parts,
        "seed": rng.randrange(2**32),
        "guidance": round(rng.uniform(lo, hi), 2),
        "steps": cfg["num_inference_steps"],
        "width": cfg["width"],
        "height": cfg["height"],
        "image_path": f"images/{class_dir_name(cls)}/{image_id}.jpg",
    }
    if src:
        row.update({
            "mode": "img2img",
            "strength": rng.choice(strengths or cfg["strengths"]),
            "source_id": src["id"],
            "source_image": src["file"],  # relative to the sources folder
            "source_split": src["split"],
            "source_flaws": src["flaws"],
            "source_unrecognizable": src["unrecognizable"],
        })
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell.yaml)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing manifest that differs (changes prompts/seeds of a run in progress)")
    p.add_argument("--show", type=int, default=12, help="print this many sample prompts")
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    out = run_dir(cfg, args.pilot)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.jsonl"

    rows = build_manifest(cfg, args.pilot)
    existing = read_jsonl(path)
    if existing and existing != rows and not args.force:
        sys.exit(f"{path} exists and differs from the current config/prompts. "
                 "Re-run with --force only if no images from the old manifest should be kept.")
    write_jsonl(path, rows)

    counts = Counter(r["class"] for r in rows)
    print(f"Wrote {len(rows)} entries for {len(counts)} classes "
          f"({min(counts.values())}-{max(counts.values())} per class) to {path}")
    rng = random.Random(0)
    for r in rng.sample(rows, min(args.show, len(rows))):
        print(f"  [{r['class']}] g={r['guidance']}  {r['prompt']}")


if __name__ == "__main__":
    main()
