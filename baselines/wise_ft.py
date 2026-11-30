"""Weight averaging (WiSE-FT) between the original ImageNet model and a fine-tuned one, to win
back robustness (e.g. on VizWiz) that fine-tuning lost. No training: minutes, not hours.

    python -m baselines.wise_ft --ckpt <data root>/runs/baselines/cls/resnet50_tiny+es_s0/best.pt

blended weights = (1 - alpha) * pretrained + alpha * fine-tuned, for each --alphas value.
alpha 0 = the original ImageNet model (its classifier rows for our 200 classes), alpha 1 = the
fine-tuned model. Tiny-ImageNet's 200 classes are ImageNet classes, so the pretrained model's
own classifier rows serve as its 200-class head. Takes checkpoints from baselines.classifier.

To pick alpha without peeking at test data: choose on ES tune AE accuracy and on vizwiz_dev
(a fixed random half of the VizWiz photos); report ES test and vizwiz_test (the other half).
Writes wise_ft.csv next to the checkpoint.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T

from camawaremoe.utils.device import pick_device
from generation.gan.amp import Precision

from .classes import IMAGENET_1K_WNIDS, TINY_WNIDS
from .classifier import MEAN, STD, allowed_classes, build_model, evaluate, read_vizwiz
from .data import read_index


def head_name(arch):
    return "fc" if arch == "resnet50" else "classifier.3" if arch == "mobilenet_v3_large" else "classifier.1"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="best.pt from baselines.classifier")
    ap.add_argument("--vizwiz-test", default="", help="another VizWiz CSV (path, labels) than the index's")
    ap.add_argument("--no-vizwiz", action="store_true", help="don't test on VizWiz")
    ap.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="subsample every set (testing only)")
    ap.add_argument("--random-pretrained", action="store_true", help="testing only: no download")
    ap.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    args = ap.parse_args(argv)

    dev = pick_device(args.device)
    prec = Precision(dev)
    ck = torch.load(args.ckpt, map_location="cpu")
    arch = ck["args"]["arch"]
    res = ck["args"]["res"]
    args.n_classes = len(TINY_WNIDS)

    # Pretrained model, with its 1000-way head cut down to our 200 classes (same order as TINY_WNIDS).
    rows = torch.tensor([IMAGENET_1K_WNIDS.index(w) for w in TINY_WNIDS])
    pre = build_model(arch, len(IMAGENET_1K_WNIDS), pretrained=not args.random_pretrained)
    pre_sd = pre.state_dict()
    h = head_name(arch)
    pre_sd[f"{h}.weight"] = pre_sd[f"{h}.weight"][rows].clone()
    pre_sd[f"{h}.bias"] = pre_sd[f"{h}.bias"][rows].clone()
    ft_sd = ck["model"]

    # Evaluation sets: ES tune (for choosing alpha), ES test, clean Tiny, VizWiz split in two halves.
    es, tiny = read_index("imagenet_es", args.index), read_index("tiny_imagenet", args.index)
    lim = (lambda d: d.sample(min(args.limit, len(d)), random_state=0)) if args.limit else (lambda d: d)
    sets = {"es_tune": lim(es[(es.split == "es-val") & (es.role == "tune")]),
            "es_test": lim(es[es.split == "es-test"]),
            "tiny_clean": lim(tiny[tiny.role == "tune"])}
    args.restrict_to = None
    vz = read_vizwiz(args)
    if vz is not None:
        args.restrict_to = allowed_classes(vz)
        dev_mask = np.random.default_rng(0).random(len(vz)) < 0.5
        sets["vizwiz_dev"], sets["vizwiz_test"] = lim(vz[dev_mask]), lim(vz[~dev_mask])
    tf = T.Compose([T.Resize(res, antialias=True), T.CenterCrop(res), T.ToTensor(), T.Normalize(MEAN, STD)])

    model = build_model(arch, args.n_classes, pretrained=False).to(dev)
    rows_out = []
    for a in [float(x) for x in args.alphas.split(",")]:
        blend = {k: ((1 - a) * pre_sd[k].float() + a * v.float()).to(v.dtype) if v.is_floating_point() else v
                 for k, v in ft_sd.items()}
        model.load_state_dict(blend)
        r = evaluate(model, sets, tf, args, dev, prec)
        r = {k: v for k, v in r.items() if "light=" not in k}
        rows_out.append({"alpha": a, **{k: round(100 * v, 2) for k, v in r.items()}})
        print(f"alpha {a:.2f}: " + "  ".join(f"{k} {100 * v:.1f}" for k, v in r.items()), flush=True)
    out = Path(args.ckpt).parent / "wise_ft.csv"
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
