"""Grid of generated images, one row per class, for eyeballing a pilot (or a sample of a run).

Captions show the image id and, once the filter has run, its CLIP rank (red = rejected).
For img2img runs, each image has its source photo inset in the top-left corner and the caption
adds the strength (s0.7).

    python -m camawaremoe.generation.contact_sheet --pilot
    python -m camawaremoe.generation.contact_sheet --per-class 8 --classes "pot" "fly" "stage"
"""

import argparse
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

from ..utils.io import read_jsonl
from .common import load_generation_config, locate, run_dir, sources_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell.yaml)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--classes", nargs="+", help="class names to include (default: all in the manifest)")
    p.add_argument("--per-class", type=int, default=10)
    p.add_argument("--thumb", type=int, default=256)
    p.add_argument("--out", help="output path (default: <run dir>/contact_sheet.jpg)")
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    out = run_dir(cfg, args.pilot)
    meta = {m["id"]: m for m in read_jsonl(out / "metadata.jsonl")}

    rows = defaultdict(list)
    for r in read_jsonl(out / "manifest.jsonl"):
        if args.classes and r["class"] not in args.classes:
            continue
        where, path = locate(out, r)
        if path is not None and len(rows[r["class"]]) < args.per_class:
            rows[r["class"]].append((r, where, path))
    if not rows:
        raise SystemExit("No generated images found for the selected classes.")

    t, label_w, cap_h = args.thumb, 180, 18
    font = ImageFont.load_default(size=14)
    sheet = Image.new("RGB", (label_w + t * args.per_class, (t + cap_h) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for y, (name, items) in enumerate(rows.items()):
        top = y * (t + cap_h)
        draw.text((8, top + t // 2), name, fill="black", font=font)
        for x, (r, where, path) in enumerate(items):
            left = label_w + x * t
            sheet.paste(Image.open(path).convert("RGB").resize((t, t)), (left, top))
            if r.get("source_image"):
                inset = Image.open(sources_dir(cfg) / r["source_image"]).convert("RGB").resize((t // 3, t // 3))
                sheet.paste(inset, (left, top))
                draw.rectangle((left, top, left + t // 3, top + t // 3), outline="white", width=2)
            m = meta.get(r["id"])
            caption = r["id"] + (f" s{r['strength']}" if "strength" in r else "") \
                + (f"  rank {m['clip_rank']}" if m else "")
            draw.text((left + 4, top + t + 1), caption, font=font,
                      fill="red" if where == "rejected" else "black")

    dest = args.out or out / "contact_sheet.jpg"
    sheet.save(dest, quality=90)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
