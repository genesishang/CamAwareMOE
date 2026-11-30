"""Weight averaging (WiSE-FT) between the original ImageNet model and a fine-tuned one, to win
back robustness (e.g. on VizWiz) that fine-tuning lost. No training: minutes, not hours.

    python -m classify.wise_ft --ckpt runs/cls/resnet50_real_seed0/best.pt \
        --imagenet-wnids data/index/imagenet_wnids.txt --vizwiz-test data/index/vizwiz_test.csv

blended weights = (1 - alpha) * pretrained + alpha * fine-tuned, for each --alphas value.
alpha 0 = the original ImageNet model (its classifier rows for our 200 classes), alpha 1 = the
fine-tuned model. Tiny-ImageNet's 200 classes are ImageNet classes, so the pretrained model's
own classifier rows serve as its 200-class head.

--imagenet-wnids: text file with the 1000 ImageNet class ids (n01440764, ...) in the model's
output order (one per line). The standard order is the sorted list of the 1000 wnids.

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

import config as C
from classify.train_classifier import MEAN, STD, build_model, evaluate
from gan.amp import Precision


def head_name(arch):
    return "fc" if arch == "resnet50" else "classifier.3" if arch == "mobilenet_v3_large" else "classifier.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--imagenet-wnids", required=True)
    ap.add_argument("--vizwiz-test", default="")
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="subsample every set (testing only)")
    ap.add_argument("--random-pretrained", action="store_true", help="testing only: no download")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    prec = Precision(dev)
    ck = torch.load(args.ckpt, map_location="cpu")
    arch = ck["args"]["arch"]
    res = ck["args"]["res"]
    classes = Path(C.CLASSES_FILE).read_text().split()
    args.n_classes = len(classes)

    # Pretrained model, with its 1000-way head cut down to our 200 classes (same order as classes.txt).
    inet = [w.strip() for w in Path(args.imagenet_wnids).read_text().split() if w.strip()]
    missing = [w for w in classes if w not in inet]
    if missing:
        raise SystemExit(f"{len(missing)} of our classes are not in the ImageNet list, e.g. {missing[:3]}")
    rows = torch.tensor([inet.index(w) for w in classes])
    pre = build_model(arch, len(inet), pretrained=not args.random_pretrained)
    if args.random_pretrained:   # testing: a random 1000-way head
        pre = build_model(arch, len(inet), pretrained=False)
    pre_sd = pre.state_dict()
    h = head_name(arch)
    pre_sd[f"{h}.weight"] = pre_sd[f"{h}.weight"][rows].clone()
    pre_sd[f"{h}.bias"] = pre_sd[f"{h}.bias"][rows].clone()
    ft_sd = ck["model"]

    # Evaluation sets: ES tune (for choosing alpha), ES test, clean Tiny, VizWiz split in two halves.
    es, tiny = pd.read_csv(C.ES_INDEX), pd.read_csv(C.TINY_INDEX)
    lim = (lambda d: d.sample(min(args.limit, len(d)), random_state=0)) if args.limit else (lambda d: d)
    sets = {"es_tune": lim(es[(es.split == "es-val") & (es.role == "tune")]),
            "es_test": lim(es[es.split == "es-test"]),
            "tiny_clean": lim(tiny[tiny.role == "tune"])}
    args.restrict_to = None
    if args.vizwiz_test:
        vz = pd.read_csv(args.vizwiz_test)
        if "label" not in vz:
            vz["label"] = vz["labels"].astype(str).str.split(";").str[0].astype(int)
        allowed = vz["labels"] if "labels" in vz else vz["label"]
        args.restrict_to = sorted({int(c) for ls in allowed for c in str(ls).split(";")})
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
