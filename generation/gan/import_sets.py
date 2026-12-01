"""Use Genesis's GAN sets in place of ours: his images go where our GANs make theirs, and ours aren't generated.

    python -m generation.gan.import_sets --from <folder>     # e.g. --from genesis_gan (under the data root)

<folder> holds his three sets (camera-moe's GAN output), each <wnid>/<image>.jpg + index_train.csv:

    synth_es_manual  -> synthetic/gan_es_v2/gan_es_v2_pc150_p0/                    (GAN 1, part 0, manual settings)
    synth_es_auto    -> synthetic/gan_es_v2/gan_es_v2_pc150_p1/                    (GAN 1, part 1, auto-exposure)
    synth_vizwiz     -> synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2/  (GAN 2, part 2)

Before anything is replaced, each set is checked: its source column, its camera rows, and that it is exactly the
photos our part rule picks for that part (generate.tiny_part on the baselines index; needs python -m
baselines.index), with the same labels. A set that fails is left alone, and the command stops.

Each set is written in our layout, as generate would: images/<wnid>/<tiny image>_v0.jpg, metadata.jsonl (his camera
settings as our camera rows) and index_train.csv (his rows and values, paths rewritten for this data root), plus
imported.json saying where it came from. It is built next to the set and swapped in at the end; a set of ours
already there is kept as <set>_ours/ (with its realism and label checks). generate won't write into a set with
imported.json, even with --force, so scripts/gan_pipeline.sh (and Start all four) runs realism and label_check on
his images instead of making new ones. To go back to ours: delete the set and rename <set>_ours.

Re-running skips sets already imported; --force imports them again (from --from), --only picks some.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from camawaremoe.utils.io import write_jsonl
from camawaremoe.utils.paths import resolve_data_path

from .common import IMPORTED, data_path, images_dir, load_gan_config, paired

# (his folder, our config, part, settings): where each of his sets goes, and the set our pipeline would make there.
IMPORTS = (
    ("synth_es_manual", "configs/generate/gan_es_v2.yaml", 0, "grid"),
    ("synth_es_auto", "configs/generate/gan_es_v2.yaml", 1, "auto"),
    ("synth_vizwiz", "configs/generate/cyclegan_vizwiz.yaml", 2, None),
)


def tiny_stem(name):
    """'n01443537_1_v0.jpg' or 'n01443537_1.jpg' -> 'n01443537_1' (the Tiny ImageNet image it was made from)."""
    stem = Path(name).stem
    return stem[:-3] if stem.endswith("_v0") else stem


def camera(row):
    """His index row's camera as our metadata camera (generation.gan.settings.sample_camera's format)."""
    if row["capture"] == "manual":
        return {"mode": "param_control", "light": row["light"], "iso": int(float(row["iso"])),
                "shutter_s": float(row["shutter"]), "aperture": float(row["aperture"])}
    if row["capture"] == "auto":
        return {"mode": "auto_exposure", "light": row["light"], "iso": None, "shutter_s": None, "aperture": None}
    sys.exit(f"Unknown capture {row['capture']!r} in a camera set (expected manual or auto).")


def set_config(config, part, settings, per_class=None):
    cfg = load_gan_config(config)
    g = cfg["generate"]
    g["part"] = part
    if per_class:
        g["per_class"] = per_class
    if settings:
        g["settings"] = settings
    return cfg


def check(src, cfg, rows, settings):
    """Stop unless his rows are the set our pipeline would make: source, cameras, and the same photos and labels.
    Returns {tiny stem: our source row} in our order."""
    from .generate import sources

    where = src / "index_train.csv"
    want = cfg["generate"].get("source", cfg["mode"])
    bad = {r["source"] for r in rows} - {want}
    if bad:
        sys.exit(f"{where}: source {sorted(bad)}, expected {want!r}: not the set for {cfg['output_dir']}.")
    if paired(cfg):
        capture = {"grid": "manual", "auto": "auto"}[settings]
        if {r["capture"] for r in rows} != {capture}:
            sys.exit(f"{where}: capture {sorted({r['capture'] for r in rows})}, expected only {capture!r}.")
    ours = {s["stem"]: s for s in sources(cfg)}
    his = {}
    for r in rows:
        stem = tiny_stem(r["path"])
        if stem in his:
            sys.exit(f"{where}: {stem} appears twice (only 1 variant per photo is expected).")
        his[stem] = r
    missing, extra = sorted(set(ours) - set(his)), sorted(set(his) - set(ours))
    if missing or extra:
        sys.exit(f"{where}: not the same photos as our part {cfg['generate']['part']}: {len(missing)} of ours missing "
                 f"(e.g. {missing[:3]}), {len(extra)} not in it (e.g. {extra[:3]}). Nothing was replaced.")
    wrong = [s for s, o in ours.items() if (his[s]["wnid"], int(his[s]["label"])) != (o["wnid"], o["label"])]
    if wrong:
        sys.exit(f"{where}: {len(wrong)} rows with another wnid / label than ours (e.g. {wrong[0]}).")
    lost = [s for s in ours if not (src / his[s]["wnid"] / Path(his[s]["path"]).name).exists()]
    if lost:
        sys.exit(f"{src}: {len(lost)} images in index_train.csv aren't in the folder (e.g. {lost[0]}).")
    return ours, his


def import_set(src, config, part, settings=None, per_class=None, force=False):
    """Import one of his sets (folder src) as our set for config / part / settings. Returns the set's folder."""
    src = Path(src)
    cfg = set_config(config, part, settings, per_class)
    dest = images_dir(cfg)
    if (dest / IMPORTED).exists() and not force:
        print(f"{dest} already holds {src.name} (imported.json): skipping (--force imports it again).")
        return dest
    index = src / "index_train.csv"
    if not index.exists():
        sys.exit(f"{index} not found: --from should hold his set folders ({', '.join(i[0] for i in IMPORTS)}).")
    with open(index, newline="") as f:
        reader = csv.DictReader(f)
        cols, rows = reader.fieldnames, list(reader)
    ours, his = check(src, cfg, rows, settings)

    tmp = dest.with_name(dest.name + ".importing")
    shutil.rmtree(tmp, ignore_errors=True)
    meta, index_rows = [], []
    for stem, o in ours.items():
        h = his[stem]
        image_id = f"{stem}_v0"
        row = {"id": image_id, "wnid": o["wnid"], "label": o["label"], "class": o["name"],
               "file": f"images/{o['wnid']}/{image_id}.jpg", "kept": True, "source_id": f"tiny:{stem}",
               "generator": cfg["mode"], "imported_from": f"genesis:{src.name}"}
        if paired(cfg):
            row["camera"] = camera(h)
        (tmp / row["file"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / h["wnid"] / Path(h["path"]).name, tmp / row["file"])
        meta.append(row)
        index_rows.append({**h, "path": data_path(dest / row["file"])})
    write_jsonl(tmp / "metadata.jsonl", meta)
    with open(tmp / "index_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(index_rows)

    kept = None
    if dest.exists():
        if (dest / IMPORTED).exists():           # --force: an earlier import of his, replaced by this one
            shutil.rmtree(dest)
        else:                                    # ours: kept beside it
            kept = dest.with_name(dest.name + "_ours")
            if kept.exists():
                shutil.rmtree(tmp)
                sys.exit(f"{kept} already exists: move it away (or delete it) before replacing {dest} again.")
            dest.rename(kept)
    (tmp / IMPORTED).write_text(json.dumps({
        "from": "Genesis's GAN set (camera-moe)", "folder": src.name, "source": str(src.resolve()),
        "images": len(meta), "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "ours_kept_as": kept.name if kept else None, "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }, indent=1))
    tmp.rename(dest)
    print(f"{src.name}: {len(meta)} images -> {dest}" + (f" (ours kept as {kept.name})" if kept else ""))
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="src", required=True,
                   help="folder with his set folders (relative to the data root, or absolute)")
    p.add_argument("--only", nargs="+", choices=[i[0] for i in IMPORTS], help="import only these sets")
    p.add_argument("--force", action="store_true", help="import again a set already imported")
    args = p.parse_args(argv)

    root = resolve_data_path(args.src)
    todo = [i for i in IMPORTS if not args.only or i[0] in args.only]
    for name, *_ in todo:                         # all there before any set is touched
        if not (root / name / "index_train.csv").exists():
            sys.exit(f"{root / name / 'index_train.csv'} not found.")
    for name, config, part, settings in todo:
        import_set(root / name, config, part, settings, force=args.force)


if __name__ == "__main__":
    main()
