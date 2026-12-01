"""Step 3: turn clean Tiny ImageNet images into training images (GAN or diffusion, any mode).

    python -m generation.gan.generate --config configs/generate/gan_es_v2.yaml
    python -m generation.gan.generate --config configs/generate/diff_es.yaml --per-class 150 --part 0 --settings grid

Writes the same layout as a filtered FLUX run, so a configs/data/ entry with kind: synthetic reads it:

    images/<idx>_<class>/<tiny image>_v<k>.jpg      (classes: tiny: images/<wnid>/<tiny image>_v<k>.jpg)
    metadata.jsonl      one row per image: id, imagenet_idx (tiny: wnid, label), class, file, kept (always
                        true: there is no filter), source_id (the Tiny ImageNet image: its variants stay in one split),
                        generator, and camera ({mode, light, iso, shutter_s, aperture}; camera modes only,
                        iso/shutter_s/aperture None for auto_exposure)
    generation_config.json   the config and checkpoint the images came from

The camera modes (gan_es, diff_es) pick each image's camera with `generate.settings` (configs/generate/gan_es_v2.yaml),
seeded by the image id, so a resumed or repeated run gets the same cameras. Re-running skips images already on
disk; --force regenerates all (needed after retraining, or to switch checkpoint). --checkpoint G_epochNN.pt
makes the images with a snapshot instead of last.pt (the best epoch, say, by evaluate and extra_checks).

Which images: generate.classes: ours = the Tiny ImageNet train images of our 55 classes (GAN index), labelled
with our classes; tiny = all 200 Tiny ImageNet classes, the train images of the baselines' index (python -m
baselines.index; never its held-out 50 per class), labelled with Tiny ids (class order of classes.txt), with
the wnid on every row. tiny sets also get index_train.csv in the team's format (path, wnid, label, role,
source, has_settings, capture, light, iso, shutter, aperture), so Genesis's and Sri's loaders read them, and
baselines.train --extra takes the folder or the CSV.

Class-balanced, disjoint sets: `generate.per_class: N` with `generate.part: k` (or --per-class / --part)
uses N clean images per class, slice k of a fixed per-class shuffle, so parts 0, 1, 2, ... never share a
source image. The shuffle doesn't depend on the config, so every model's part k uses the same images. For
classes: tiny it is Genesis's rule (camera-moe/gan/generate.py: shuffle the train rows with random_state=0,
then rows k*N..(k+1)*N-1 of each class), so part k is the same photos as his GAN sets. The model is the
run's own (trained once); each part's images and metadata.jsonl go to a folder of their own inside the
run's, <output_dir>/<name>_pc<N>_p<k> (e.g. synthetic/diff_es/diff_es_pc150_p0). Camera modes: --settings
grid / auto makes a manual-settings or an auto-exposure set.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

from camawaremoe.classes import class_dir_name, load_classes
from camawaremoe.utils.device import pick_device
from camawaremoe.utils.io import write_jsonl
from camawaremoe.utils.paths import resolve_data_path

from .amp import Precision
from .common import (
    IMPORTED,
    add_part_args,
    apply_part_args,
    checkpoint,
    data_path,
    done_marker,
    guard_settings,
    images_dir,
    load_gan_config,
    paired,
    read_index,
    resolve_checkpoint,
)
from .data import load_clean
from .models import Generator, ResnetGenerator
from .settings import COND_DIM, condition, sample_camera


def load_generator(cfg, dev, path=None):
    """(generator, res) from last.pt, or from another checkpoint (a snapshot). Camera modes: G(clean, condition);
    cyclegan: G(clean); diff_vizwiz: G(clean, prompts). Images in and out are [-1, 1] tensors."""
    path = path or checkpoint(cfg)
    if not path.exists():
        sys.exit(f"No checkpoint at {path}: run python -m generation.gan.train --config <this config> first.")
    if cfg["mode"] == "diff_es":
        from generation.diffusion.camera import load_sampler
        return load_sampler(cfg, dev, path)
    if cfg["mode"] == "diff_vizwiz":
        from generation.diffusion.vizwiz import load_img2img
        return load_img2img(cfg, dev, path)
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


def tiny_part(df, per_class, part):
    """Genesis's part rule (camera-moe/gan/generate.py), on the baselines index's Tiny train rows: shuffle with
    random_state=0, number the rows within each class, keep rows part*N .. (part+1)*N - 1. The index lists the
    same rows in the same order as his, so part k is the same photos as his GAN sets."""
    df = df.sample(frac=1, random_state=0)
    k = df.groupby("wnid").cumcount()
    df = df[(k >= part * per_class) & (k < (part + 1) * per_class)]
    short = per_class - df.groupby("wnid").size()
    if (short > 0).any():
        print(f"Warning: {(short > 0).sum()} class(es) have fewer than {per_class} images left for part {part}.")
    return df.sort_values("path").reset_index(drop=True)


def tiny_names(cfg):
    """{wnid: class name} from Tiny ImageNet's words.txt (the first of its names, e.g. 'goldfish')."""
    path = resolve_data_path(cfg["data"]["tiny_imagenet"]) / "words.txt"
    if not path.exists():
        sys.exit(f"{path} not found: it comes with Tiny ImageNet (scripts/download_tiny_imagenet.sh).")
    names = {}
    for line in path.read_text().splitlines():
        wnid, _, words = line.partition("\t")
        names[wnid] = words.split(",")[0].strip()
    return names


def sources(cfg):
    """The clean images to turn into training images: dicts with path, stem, label, and per classes: tiny the
    wnid and class name, or per classes: ours our class dict. Fixed order; a part when generate.per_class is set."""
    gcfg = cfg["generate"]
    per_class, part = int(gcfg.get("per_class") or 0), int(gcfg.get("part") or 0)
    which = gcfg.get("classes", "ours")
    if which == "tiny":
        from baselines.data import read_index as read_baselines_index
        try:
            df = read_baselines_index("tiny_imagenet")
        except FileNotFoundError as e:
            sys.exit(f"{e} (generate.classes: tiny reads the Tiny ImageNet train images from it).")
        df = df[df.role == "train"].reset_index(drop=True)  # never the held-out 50 per class
        if per_class:
            df = tiny_part(df, per_class, part)
        names = tiny_names(cfg)
        return [{"path": p, "stem": Path(p).stem, "label": int(lab), "wnid": w, "name": names.get(w, w)}
                for p, lab, w in zip(df.path, df.label, df.wnid, strict=True)]
    if which != "ours":
        sys.exit(f"generate.classes: {which!r}: use ours (our 55 classes) or tiny (all 200 Tiny ImageNet classes).")
    classes = load_classes()
    tiny = [r for r in read_index(cfg, "tiny") if r["label"] is not None]
    if per_class:
        tiny = part_of(tiny, per_class, part)
    return [{"path": r["path"], "stem": Path(r["path"]).stem, "label": r["label"], "cls": classes[r["label"]]}
            for r in tiny]


def plan(cfg, limit=0):
    """Every image to make: (source, id, metadata row), in a fixed order."""
    gcfg = cfg["generate"]
    tiny = sources(cfg)
    if limit:
        tiny = tiny[:limit]
    jobs = []
    for r in tiny:
        stem = r["stem"]
        for v in range(gcfg["variants"]):
            image_id = f"{stem}_v{v}"
            if "cls" in r:
                cls = r["cls"]
                row = {"id": image_id, "imagenet_idx": cls["imagenet_idx"], "class": cls["name"],
                       "file": f"images/{class_dir_name(cls)}/{image_id}.jpg"}
            else:
                row = {"id": image_id, "wnid": r["wnid"], "label": r["label"], "class": r["name"],
                       "file": f"images/{r['wnid']}/{image_id}.jpg"}
            row.update({"kept": True, "source_id": f"tiny:{stem}", "generator": cfg["mode"]})
            if paired(cfg):
                rng = random.Random(f"{cfg['seed']}:{image_id}")
                row["camera"] = sample_camera(rng, gcfg["settings"], gcfg["p_auto"])
            jobs.append((r, image_id, row))
    return jobs


def write_handoff(cfg, out, rows):
    """index_train.csv in the team's format (Genesis's GAN sets), for classes: tiny sets."""
    cols = ["path", "wnid", "label", "role", "source", "has_settings", "capture", "light", "iso", "shutter", "aperture"]
    source = cfg["generate"].get("source", cfg["mode"])
    with open(out / "index_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            cam = r.get("camera")
            manual = bool(cam) and cam["mode"] == "param_control"
            w.writerow({"path": data_path(out / r["file"]), "wnid": r["wnid"], "label": r["label"], "role": "train",
                        "source": source, "has_settings": manual,
                        "capture": ("manual" if manual else "auto") if cam else "",
                        "light": cam["light"] if cam else "", "iso": cam["iso"] if manual else "",
                        "shutter": cam["shutter_s"] if manual else "", "aperture": cam["aperture"] if manual else ""})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--limit", type=int, default=0, help="only the first N clean images (quick checks)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--force", action="store_true", help="regenerate every image, even ones on disk")
    p.add_argument("--checkpoint", help="a snapshot in model/ (e.g. G_epoch08.pt) instead of last.pt")
    add_part_args(p)  # --per-class, --part, --settings
    args = p.parse_args(argv)

    cfg = apply_part_args(load_gan_config(args.config), args)
    out = images_dir(cfg)
    if (out / IMPORTED).exists():
        print(f"{out} holds Genesis's images ({IMPORTED}, from python -m generation.gan.import_sets): nothing to "
              "generate, even with --force. To make ours there, delete it (or rename it back from its _ours copy).")
        return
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
            if paired(cfg):
                m = torch.from_numpy(np.stack([condition(row["camera"]) for _, _, row in chunk])).to(dev)
                fake = G(clean, m)
            elif cfg["mode"] == "diff_vizwiz":
                fake = G(clean, [cfg["generate"]["prompt"].format(name=row["class"]) for _, _, row in chunk])
            else:
                fake = G(clean)
        for (_, _, row), img in zip(chunk, fake.float() * 0.5 + 0.5, strict=True):
            path = out / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            TF.to_pil_image(img.clamp(0, 1).cpu()).save(path, quality=quality)
        print(f"{min(s + bs, len(todo))}/{len(todo)}", flush=True)
    write_jsonl(out / "metadata.jsonl", [row for _, _, row in jobs])
    if cfg["generate"].get("classes") == "tiny":
        write_handoff(cfg, out, [row for _, _, row in jobs])
    print(f"Wrote {len(jobs)} rows to {out / 'metadata.jsonl'}. Train on it with a configs/data/ entry "
          f"(kind: synthetic, runs: [{data_path(out)}]).")


if __name__ == "__main__":
    main()
