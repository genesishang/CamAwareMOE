"""Tiny ImageNet (CS231n): 200 ImageNet classes at 64x64, 500 train and 50 val photos per class.

Only 55 of its 200 classes are ours (the same 55 as ImageNet-ES, which re-shoots Tiny ImageNet
photos), so it adds few class-labelled images. Every image is still usable where no class label is
needed, such as learning camera settings from simulated shots. The unlabelled test split isn't
downloaded. Get the data with scripts/download_tiny_imagenet.sh; this prints a summary:

    python -m camawaremoe.data.tiny_imagenet
"""

import argparse
from collections import Counter

from ..classes import load_classes, wordnet_index
from ..utils.paths import resolve_data_path

DEFAULT_ROOT = "tiny_imagenet"
SPLITS = ("train", "val")


def _val_wnids(root):
    """{val image file name: WordNet id} from val/val_annotations.txt (name, wnid, box)."""
    path = root / "val" / "val_annotations.txt"
    if not path.exists():
        return {}
    return dict(line.split("\t")[:2] for line in path.read_text().splitlines() if line.strip())


def scan(root=None, splits=SPLITS, ours_only=False):
    """Every Tiny ImageNet image on disk as a row: path (relative to root), split, wnid, label
    (index in our 200 classes, or None) and class (our name, or None)."""
    root = resolve_data_path(root or DEFAULT_ROOT)
    index = wordnet_index()
    names = [c["name"] for c in load_classes()]
    rows = []
    for split in splits:
        if split == "train":
            # train/<wnid>/images/<wnid>_<k>.JPEG
            found = [(p, p.parent.parent.name) for p in sorted((root / "train").glob("*/images/*.JPEG"))]
        elif split == "val":
            wnids = _val_wnids(root)
            found = [(p, wnids.get(p.name)) for p in sorted((root / "val" / "images").glob("*.JPEG"))]
        else:
            raise ValueError(f"unknown Tiny ImageNet split '{split}': use train or val")
        for path, wnid in found:
            if wnid is None:
                raise ValueError(f"{path.name} isn't in val/val_annotations.txt: "
                                 "re-run scripts/download_tiny_imagenet.sh")
            label = index.get(wnid)
            if ours_only and label is None:
                continue
            rows.append({"path": str(path.relative_to(root)), "split": split, "wnid": wnid, "label": label,
                         "class": names[label] if label is not None else None})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", help=f"Tiny ImageNet folder (default: <data root>/{DEFAULT_ROOT})")
    args = p.parse_args()

    rows = scan(args.root)
    if not rows:
        raise SystemExit("No Tiny ImageNet images found. Run scripts/download_tiny_imagenet.sh first.")
    ours = [r for r in rows if r["label"] is not None]
    print(f"{len(rows)} images, {len({r['wnid'] for r in rows})} classes; "
          f"{len(ours)} images in {len({r['label'] for r in ours})} of our classes")
    all_counts, our_counts = Counter(r["split"] for r in rows), Counter(r["split"] for r in ours)
    for split in SPLITS:
        print(f"  {split:6s} {all_counts[split]:7d} images, {our_counts[split]:6d} in our classes")


if __name__ == "__main__":
    main()
