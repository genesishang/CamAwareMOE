"""Step 2: train the generator. Writes <output_dir>/model/: last.pt, sample grids, train_config.json.

    python -m generation.gan.train --config configs/generate/diff_es.yaml
    python -m generation.gan.train --config configs/generate/diff_vizwiz.yaml

diff_es: clean original + camera condition -> camera photo (generation.diffusion.camera). With
    train.snapshot_every: N, a snapshot model/G_epochNN.pt every N epochs, to pick the best epoch (evaluate,
    extra_checks and generate take --checkpoint G_epochNN.pt).
diff_vizwiz: a VizWiz-look LoRA on Stable Diffusion 1.5 (generation.diffusion.vizwiz).
The GANs themselves are Genesis's (genesis-gan branch); this repo no longer trains its own.

An existing checkpoint is never overwritten silently: retraining needs --force (and then the run's
images must be regenerated with generate --force). model/train_done.json marks a finished training;
a checkpoint without it is from a stopped one (there is no resume: retrain with --force).
"""

import argparse
import json
import random
import sys

import torch

from camawaremoe.utils.device import pick_device

from .amp import Precision
from .common import (
    checkpoint,
    done_marker,
    guard_settings,
    load_gan_config,
    model_dir,
    snapshots,
    train_settings,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="config (default: configs/generate/diff_es.yaml)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (quick checks)")
    p.add_argument("--workers", type=int, help="data loader workers (default: the config's num_workers)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--force", action="store_true", help="retrain even though a checkpoint exists")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    out = model_dir(cfg)
    if checkpoint(cfg).exists() and not args.force:
        if not done_marker(cfg).exists():
            sys.exit(f"{checkpoint(cfg)} is from a training that was stopped before it finished. Training can't "
                     "resume: start it again with --force.")
        sys.exit(f"{checkpoint(cfg)} exists. Retrain with --force (then regenerate the images with "
                 "generate --force), or use a new output_dir in a new config.")
    done_marker(cfg).unlink(missing_ok=True)
    for old in snapshots(cfg):  # from an earlier training: they'd pass for this one's
        old.unlink()
    # Without a checkpoint there's no model to protect (e.g. a training that failed at once): new settings may replace
    # the saved ones.
    guard_settings(out / "train_config.json", train_settings(cfg), args.force or not checkpoint(cfg).exists(),
                   "a model")
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    dev = pick_device(args.device)
    prec = Precision(dev)
    print(f"device: {prec.describe()}")
    workers = cfg["train"]["num_workers"] if args.workers is None else args.workers
    if cfg["mode"] == "diff_es":
        from generation.diffusion.camera import train as trainer
    else:
        from generation.diffusion.vizwiz import train as trainer
    n = trainer(cfg, dev, prec, out, args.max_steps, workers)
    done_marker(cfg).write_text(json.dumps({"steps": n, "max_steps": args.max_steps or None}))
    print(f"done: {n} steps, checkpoint at {checkpoint(cfg)}")


if __name__ == "__main__":
    main()
