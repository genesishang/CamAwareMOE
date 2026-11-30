"""Checks for any synthetic set on the Tiny ImageNet classes (GAN, diffusion, Genesis's or Sri's):

    python -m generation.label_check --set synthetic/diff_es/diff_es_pc150_p0
    python -m generation.label_check --set /path/to/synth_es_manual/index_train.csv --n 3000

1. Label fidelity: does an ImageNet-pretrained ResNet-50 still see the label? Top-1 and top-5 over its 1,000
   classes, right if the image's Tiny class is there. The same for the clean Tiny photos the set was made
   from (when the set records them: source_id), so the drop the generator causes is visible.
2. A spot-check grid of --grid images (default 50) picked at random, for looking at by eye.

--set: a run folder with metadata.jsonl, or a CSV in the index format (path, label[, wnid]), anything
baselines.train --extra takes. Writes label_check.json and spot_check.png next to it (into the folder, or
next to the CSV), or to --out.
"""

import argparse
import json
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from baselines.classes import TINY_IN_1K
from baselines.data import extra_table, read_index
from camawaremoe.utils.device import pick_device
from camawaremoe.utils.paths import resolve_data_path

TF = T.Compose([T.Resize(224, antialias=True), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def topk_hits(model, paths, labels, dev, batch, workers):
    """(top-1 hits, top-5 hits) per image: is the Tiny class among the ResNet's best 1 / 5 ImageNet classes?"""
    target = torch.tensor([TINY_IN_1K[lab] for lab in labels])
    top1, top5, i = [], [], 0
    for x in DataLoader(Images(paths), batch_size=batch, num_workers=workers):
        best = model(x.to(dev)).float().topk(5, dim=1).indices.cpu()
        t = target[i:i + len(x)]
        top1 += (best[:, 0] == t).tolist()
        top5 += (best == t[:, None]).any(1).tolist()
        i += len(x)
    return top1, top5


def summary(top1, top5, labels):
    by_class = {}
    for lab, hit in zip(labels, top5, strict=True):
        by_class.setdefault(int(lab), []).append(hit)
    per_class = sorted((sum(h) / len(h), c) for c, h in by_class.items())
    return {"n": len(top1), "top1": sum(top1) / len(top1), "top5": sum(top5) / len(top5),
            "worst_classes_top5": [{"label": c, "top5": round(a, 3)} for a, c in per_class[:10]]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="run folder (metadata.jsonl) or index-format CSV")
    p.add_argument("--n", type=int, default=5000, help="images checked, at most (a random sample)")
    p.add_argument("--grid", type=int, default=50, help="images in the spot-check grid")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--out", help="folder for label_check.json and spot_check.png")
    p.add_argument("--no-download", action="store_true", help=argparse.SUPPRESS)  # tests: random weights
    args = p.parse_args(argv)

    src = Path(args.set) if Path(args.set).exists() else resolve_data_path(args.set)
    out = Path(args.out) if args.out else (src if src.is_dir() else src.parent)
    df = extra_table(args.set)
    if "role" in df:
        df = df[df.role == "train"]
    df = df.reset_index(drop=True)
    df["path"] = [str(resolve_data_path(x)) for x in df.path]
    sample = df.sample(min(args.n, len(df)), random_state=0).reset_index(drop=True)

    dev = pick_device(args.device)
    weights = None if args.no_download else torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights).to(dev).eval()
    labels = sample.label.astype(int).tolist()
    result = {"set": str(args.set), "model": "resnet50 IMAGENET1K_V2",
              "generated": summary(*topk_hits(model, sample.path.tolist(), labels, dev, args.batch, args.workers),
                                   labels)}

    # The clean Tiny photos these images were made from, if the set says (source_id "tiny:<stem>") and the
    # baselines index is there to find them.
    tiny = None
    if "source_id" in sample and sample.source_id.notna().all():
        try:
            tiny = read_index("tiny_imagenet")
        except FileNotFoundError:
            print("No baselines index (python -m baselines.index): the clean Tiny photos aren't checked.")
    if tiny is not None:
        path_of = {Path(x).stem: x for x in tiny.path}
        stems = [s.split(":", 1)[1] for s in sample.source_id]
        if all(s in path_of for s in stems):
            clean = [path_of[s] for s in stems]
            result["clean_sources"] = summary(*topk_hits(model, clean, labels, dev, args.batch, args.workers), labels)

    out.mkdir(parents=True, exist_ok=True)
    (out / "label_check.json").write_text(json.dumps(result, indent=1))
    grid = df.sample(min(args.grid, len(df)), random_state=1)
    tiles = [T.ToTensor()(Image.open(x).convert("RGB").resize((128, 128))) for x in grid.path]
    save_image(torch.stack(tiles), out / "spot_check.png", nrow=10)
    g = result["generated"]
    line = f"{args.set}: top-1 {g['top1']:.1%}, top-5 {g['top5']:.1%} on {g['n']} images"
    if "clean_sources" in result:
        c = result["clean_sources"]
        line += f" (their clean Tiny photos: top-1 {c['top1']:.1%}, top-5 {c['top5']:.1%})"
    print(line)
    print(f"Saved {out / 'label_check.json'} and {out / 'spot_check.png'}")


if __name__ == "__main__":
    main()
