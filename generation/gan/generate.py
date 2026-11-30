"""Step 3: turn clean Tiny ImageNet images of our classes into training images.

    python -m generation.gan.generate --config configs/generate/gan_es.yaml

Writes the same layout as a filtered FLUX run, so a configs/data/ entry with kind: synthetic reads it:

    images/<idx>_<class>/<tiny image>_v<k>.jpg
    metadata.jsonl      one row per image: id, imagenet_idx, class, file, kept (always true: there is
                        no filter), source_id (the Tiny ImageNet image: its variants stay in one split),
                        generator, and camera ({mode, light, iso, shutter_s, aperture}; gan_es only,
                        iso/shutter_s/aperture None for auto_exposure)
    generation_config.json   the config and checkpoint the images came from

gan_es picks each image's camera with `generate.settings` (see configs/generate/gan_es.yaml), seeded by
the image id, so a resumed or repeated run gets the same cameras. Re-running skips images already on
disk; --force regenerates all (needed after retraining, or to switch checkpoint). --checkpoint G_epochNN.pt
makes the images with a snapshot instead of last.pt (the best epoch, say, by evaluate and extra_checks).

Class-balanced, disjoint sets: `generate.per_class: N` with `generate.part: k` (or --per-class / --part)
uses N clean images per class, slice k of a fixed per-class shuffle, so parts 0, 1, 2, ... never share a
source image. The shuffle doesn't depend on the config, so both GANs' part k use the same images. The two
model is the run's own (trained once); each part's images and metadata.jsonl go to a folder of their own,
<output_dir>_pc<N>_p<k>, so each part is a separate set for configs/data/ (runs: [...]).
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

from camawaremoe.classes import class_dir_name, load_classes
from camawaremoe.utils.device import pick_device
from camawaremoe.utils.io import write_jsonl

from .amp import Precision
from .common import (
    add_part_args,
    apply_part_args,
    checkpoint,
    data_path,
    done_marker,
    guard_settings,
    images_dir,
    load_gan_config,
    read_index,
    resolve_checkpoint,
)
from .data import load_clean
from .models import Generator, ResnetGenerator
from .settings import COND_DIM, condition, sample_camera


def load_generator(cfg, dev, path=None):
    """The generator from last.pt, or from another checkpoint (a snapshot)."""
    path = path or checkpoint(cfg)
    if not path.exists():
        sys.exit(f"No checkpoint at {path}: run python -m generation.gan.train --config <this config> first.")
    ck = torch.load(path, map_location=dev)
    if cfg["mode"] == "gan_es":
        G = Generator(meta_dim=ck.get("cond_dim", COND_DIM))
        G.load_state_dict(ck["G"])
    else:
        G = ResnetGenerator()
        G.load_state_dict(ck["G_AB"])
    return G.to(dev).eval(), ck["train"]["res"]


def part_of(rows, per_class, part):
    """Slice `part` of size `per_class` from each class's images, in a fixed shuffle per class: parts
    are disjoint and balanced. Order is kept as given. Classes with too few images give what they have."""
    by_class = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    keep = set()
    short = []
    for label, items in by_class.items():
        order = sorted(items, key=lambda r: r["path"])
        random.Random(f"per_class:{label}").shuffle(order)
        chosen = order[part * per_class:(part + 1) * per_class]
        if len(chosen) < per_class:
            short.append((label, len(chosen)))
        keep.update(r["path"] for r in chosen)
    if short:
        print(f"Warning: {len(short)} class(es) have fewer than {per_class} images left for part {part} "
              f"(e.g. class {short[0][0]}: {short[0][1]}).")
    return [r for r in rows if r["path"] in keep]


def plan(cfg, limit=0):
    """Every image to make: (tiny row, id, metadata row), in a fixed order."""
    gcfg = cfg["generate"]
    if gcfg.get("classes", "ours") != "ours":
        sys.exit("generate.classes: only 'ours' is supported (other Tiny ImageNet classes have no label).")
    classes = load_classes()
    tiny = [r for r in read_index(cfg, "tiny") if r["label"] is not None]
    if gcfg.get("per_class"):
        tiny = part_of(tiny, int(gcfg["per_class"]), int(gcfg.get("part", 0)))
    if limit:
        tiny = tiny[:limit]
    jobs = []
    for r in tiny:
        cls = classes[r["label"]]
        stem = Path(r["path"]).stem
        for v in range(gcfg["variants"]):
            image_id = f"{stem}_v{v}"
            row = {"id": image_id, "imagenet_idx": cls["imagenet_idx"], "class": cls["name"],
                   "file": f"images/{class_dir_name(cls)}/{image_id}.jpg", "kept": True, "source_id": f"tiny:{stem}",
                   "generator": cfg["mode"]}
            if cfg["mode"] == "gan_es":
                rng = random.Random(f"{cfg['seed']}:{image_id}")
                row["camera"] = sample_camera(rng, gcfg["settings"], gcfg["p_auto"])
            jobs.append((r, image_id, row))
    return jobs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es.yaml)")
    p.add_argument("--limit", type=int, default=0, help="only the first N clean images (quick checks)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--force", action="store_true", help="regenerate every image, even ones on disk")
    p.add_argument("--checkpoint", help="a snapshot in model/ (e.g. G_epoch08.pt) instead of last.pt")
    add_part_args(p)
    args = p.parse_args(argv)

    cfg = apply_part_args(load_gan_config(args.config), args)
    out = images_dir(cfg)
    ckpt = resolve_checkpoint(cfg, args.checkpoint)
    if ckpt == checkpoint(cfg) and ckpt.exists() and not done_marker(cfg).exists():
        sys.exit(f"{checkpoint(cfg)} is from a training that was stopped before it finished: train again "
                 "(python -m generation.gan.train --config <this config> --force) before generating.")
    dev = pick_device(args.device)
    prec = Precision(dev)
    G, res = load_generator(cfg, dev, ckpt)
    # The checkpoint's time changes when the model is retrained, so old and new images can't mix.
    used = {k: cfg[k] for k in ("mode", "seed", "data", "train", "generate")}
    guard_settings(out / "generation_config.json",
                   {"config": used, "checkpoint": str(ckpt), "checkpoint_mtime": ckpt.stat().st_mtime},
                   args.force, "images")
    torch.manual_seed(cfg["seed"])

    jobs = plan(cfg, args.limit)
    todo = jobs if args.force else [j for j in jobs if not (out / j[2]["file"]).exists()]
    print(f"{len(jobs)} images planned, {len(jobs) - len(todo)} already on disk, {len(todo)} to make "
          f"({prec.describe()}).")
    bs, quality = cfg["generate"]["batch_size"], cfg["generate"]["jpeg_quality"]
    for s in range(0, len(todo), bs):
        chunk = todo[s:s + bs]
        clean = torch.stack([load_clean(r["path"], res) for r, _, _ in chunk]).to(dev)
        with torch.no_grad(), prec.autocast():
            if cfg["mode"] == "gan_es":
                m = torch.from_numpy(np.stack([condition(row["camera"]) for _, _, row in chunk])).to(dev)
                fake = G(clean, m)
            else:
                fake = G(clean)
        for (_, _, row), img in zip(chunk, fake.float() * 0.5 + 0.5, strict=True):
            path = out / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            TF.to_pil_image(img.clamp(0, 1).cpu()).save(path, quality=quality)
        print(f"{min(s + bs, len(todo))}/{len(todo)}", flush=True)
    write_jsonl(out / "metadata.jsonl", [row for _, _, row in jobs])
    print(f"Wrote {len(jobs)} rows to {out / 'metadata.jsonl'}. Train on it with a configs/data/ entry "
          f"(kind: synthetic, runs: [{data_path(out)}]).")


if __name__ == "__main__":
    main()
