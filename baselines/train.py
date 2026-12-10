"""Fine-tune a classifier on Tiny-ImageNet (+ real ES photos): MobileNetV3, ResNet-50 / 152, or the MoE.

Runs on a Mac (Apple GPU, "mps"), an NVIDIA GPU or the CPU. Needs the index (python -m baselines.index).

    # quick check that everything works (a few minutes)
    python -m baselines.train --mode clean --per-class 20 --epochs 1 --es-limit 300

    # the real runs: one per data version and seed (scripts/baselines_plan.sh runs them all)
    python -m baselines.train --mode clean --seed 0
    python -m baselines.train --mode mixed --seed 1
    # Tiny only, no real ES photos
    python -m baselines.train --mode clean --train-data tiny
    # row blv (EXPERIMENT_CHOICES.md 14): clean Tiny, BLV flaws on the ES training photos; the MoE with the flaw teacher
    python -m baselines.train --experiment blv_t --model moe --mode clean --es-flaws blv --moe-flaw-teacher --seed 0
    # row vizqa (EXPERIMENT_CHOICES.md 18): only the VizWiz QA photos a teacher labelled (baselines.vizwiz_qa)
    python -m baselines.train --experiment vizqa_a --model resnet50 --mode clean --train-data vizqa --seed 0
    # ResNet-50 + FiLM (EXPERIMENT_CHOICES.md 17): the MoE's camera settings without its experts, row film_a
    python -m baselines.train --experiment film_a --model resnet50_film --mode mixed --seed 0
    # row hard (EXPERIMENT_CHOICES.md 19): the same data; each ES photo routed only to its flaws' experts in training
    python -m baselines.train --experiment hard_t --model moe --mode clean --es-flaws blv --moe-flaw-routing hard \
        --seed 0
    # row unseen (EXPERIMENT_CHOICES.md 16): the same, without the 55 VizWiz classes (their routing is checked after)
    python -m baselines.train --experiment unseen_d --model moe --mode clean --es-flaws blv --classes no_vizwiz --seed 0
    # a row of the experiment table (EXPERIMENT_CHOICES.md 12): run folder exp3a_resnet50_s0
    python -m baselines.train --experiment 3a --model resnet50 --mode mixed --seed 0 --extra <the 3 GAN sets>
    # the MoE (EXPERIMENT_CHOICES.md 13): row 2d, and its ablations (row 8: --moe-gates fixed; 9a: --moe-settings none;
    # 9b: --moe-settings dropout; 9c: --moe-flaw-labels)
    python -m baselines.train --experiment 2d --model moe --mode mixed --seed 0
    # row cfix (EXPERIMENT_CHOICES.md 20): fixes against expert collapse, e.g. all of them at once (cfix_all)
    python -m baselines.train --experiment cfix_all --model moe --mode clean --moe-warmup-epochs 1 --moe-shared-head \
        --moe-balance-weight 0.5 --moe-importance-weight 0.5 --seed 0 --extra <row 20's hand-damaged set>
    # plus 20,000 pre-generated images, half from each set (CSVs or synthetic run folders)
    python -m baselines.train --mode clean --extra a.csv,synthetic/gan_es_v2/gan_es_v2_pc150_p0 --extra-n 20000

Data (the fixed splits in <data root>/baselines/index/):
    training    --train-data vizqa: only the VizWiz QA photos labelled by a teacher (vizwiz_qa.csv, role train;
                VizWiz-Classification photos and their near-copies left out; baselines.vizwiz_qa), --mode clean,
                one epoch = one pass over them. Otherwise:
                Tiny role=train (damaged by --mode), plus with --train-data tiny+es
                real ES photos (es-val, role=train; manual settings and auto exposure, or
                only manual with --es-captures manual; not damaged, unless --es-flaws blv:
                framing / blur / rotation / obscured rolled independently at VizWiz's rates,
                new every epoch, camera settings kept; baselines.es_flaws).
                --es-share sets the share of every batch that comes from ES.
                One epoch = as many images as Tiny's training set.
    extra       --extra CSVs (index format: path, label, optional role / wnid)
                or synthetic run folders (labels mapped to Tiny classes; images
                made from held-out Tiny images left out): pre-generated images
                that join the Tiny side of every batch. They get the normal training transform but no damage
                from --mode (--extra-mode geometric adds framing / rotation /
                obscured). The number of steps stays that of Tiny alone.
    held-out    Tiny role=tune, clean and with fixed damage (as before)
    validation  ES role=tune: a fixed ~3,000-photo sample after every epoch
                (auto-exposure and manual accuracy). best.pt = best ES-tune auto.
                At the end, the full ES-tune set is checked with best.pt.
    classes     --classes no_vizwiz: only the 145 classes VizWiz doesn't have, in every set above (training,
                held-out and ES-tune), and guesses limited to them when scoring; the 55 VizWiz classes are
                never seen, so the routing can be checked on them (baselines.expert_check --classes 55).
The test sets (ES-test, VizWiz) are only used by python -m baselines.test.

Each run writes <data root>/runs/baselines/<run-name>/ (run name = <model>_<train-data>_<mode>_s<seed>, where
<train-data> is tiny+es-all with the auto ES photos, tiny+es with manual only (the runs from before 2026-11-30);
with --experiment, exp<experiment>_<model>_s<seed>):
    model.pt       weights after the last epoch
    best.pt        weights from the epoch with the best ES-tune auto accuracy
    history.json   loss, held-out and ES-tune accuracy after every epoch
    summary.json   best epoch and the full ES-tune check
    config.json    the settings used, so the run can be repeated
ResNet-50 + FiLM runs (--model resnet50_film) train with the camera settings as the MoE does (--film-settings kl:
a teacher pass with them and a student without, plus KL; or dropout) and log loss_terms per epoch.
MoE runs also log, per epoch in history.json, the loss terms and how the router used the experts (routing): each
expert's share of the top-2 slots, and per group of training images (flaw, ES capture, synthetic) how often each
expert was the top choice; and grad_norm, the mean gradient norm per step of each expert (layer4 + fc) and of the
router: an expert near 0 is not learning. With --es-flaws blv, routing also has es_top1_by_flaw, es_top1_by_capture and
teacher_hit (the share of ES photos whose top-1 is an expert the flaw teacher's mapping gives them), and each epoch
prints the expert load.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from camawaremoe.utils.device import pick_device

from .common import runs_dir, set_name, set_seed
from .data import (
    CLASS_SETS,
    MODES,
    ESIndexed,
    MixedBatchSampler,
    TinyAugmented,
    TinyPlusES,
    class_subset,
    collate,
    es_rows,
    es_tune_sample,
    load_extra,
    make_transform,
    tiny_from_index,
    vizqa_from_index,
)
from .es_flaws import ES_FLAW_MODES, RATES_JSON, load_rates
from .evaluate import predict, summarize
from .film import FILM_SETTINGS, film_loss
from .models import MODELS, build_model, count_parameters
from .moe import EXPERT_NAMES, FLAW_ROUTING, GATES, SETTINGS, RoutingStats, grad_norms, moe_loss


def es_accuracy(model, loader, device, allowed=None):
    """ES accuracy overall and by capture type (auto / manual); guesses limited to allowed (class ids) if given."""
    df = predict(model, loader, device, allowed_classes=allowed)
    out = {"all": float(summarize(df)["overall"])}
    for cap, part in df.groupby("capture"):
        out[cap] = float(summarize(part)["overall"])
    return out, df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="clean", choices=MODES, help="which damage to add to the Tiny training images")
    p.add_argument("--train-data", default="tiny+es", choices=["tiny", "tiny+es", "vizqa"],
                   help="vizqa: only the teacher-labelled VizWiz QA photos (row vizqa)")
    p.add_argument("--es-captures", default="all", choices=["all", "manual"],
                   help="ES training photos: manual settings and auto exposure (all), or manual only (the old runs)")
    p.add_argument("--experiment", default=None,
                   help="the experiment table's row (e.g. 3a): kept in config.json; run exp<row>_<model>_s<seed>")
    p.add_argument("--data-from", default=None,
                   help="the row whose data this run trains on (rows 8 / 9: baselines.pick_best's pick); "
                        "kept in config.json for traceability")
    p.add_argument("--es-share", type=float, default=0.5, help="share of each batch from real ES photos")
    p.add_argument("--es-flaws", default="none", choices=ES_FLAW_MODES,
                   help="blv: framing / blur / rotation / obscured on the ES training photos, each rolled on its own "
                        "at VizWiz's rate, new every epoch (baselines.es_flaws); tune and test never")
    p.add_argument("--es-flaw-rates", default=str(RATES_JSON), help="the rates for --es-flaws blv")
    p.add_argument("--classes", default="all", choices=CLASS_SETS,
                   help="no_vizwiz: train and validate on the 145 classes VizWiz doesn't have (row unseen)")
    p.add_argument("--index", help="index folder (default: <data root>/baselines/index)")
    p.add_argument("--model", default="mobilenet_v3", choices=MODELS)
    moe = p.add_argument_group("MoE (--model moe; EXPERIMENT_CHOICES.md 13)")
    moe.add_argument("--moe-gates", default="router", choices=GATES,
                     help="router: top 2 of 4 experts by the router; fixed: all 4 at 1/4 each, no settings (row 8)")
    moe.add_argument("--moe-settings", default="kl", choices=SETTINGS,
                     help="kl: teacher (f = 1) and student (f = 0) passes with KL (default); dropout: one pass, "
                          "settings used for half the photos that have them, no KL (9b); none: never (9a)")
    moe.add_argument("--moe-flaw-labels", action="store_true",
                     help="also train the router on the hand-assigned expert of each named flaw (9c)")
    moe.add_argument("--moe-flaw-teacher", action="store_true",
                     help="also train the router on each ES photo's BLV flaws (needs --es-flaws blv): clean e0, blur "
                          "e1, framing e2, rotation / obscured e3, several flaws spread evenly")
    moe.add_argument("--moe-flaw-routing", default="off", choices=FLAW_ROUTING,
                     help="hard: each ES photo with known BLV flaws goes only to its flaws' experts in training (the "
                          "flaw teacher's mapping), the router learns to copy it and routes alone at test (row hard; "
                          "needs --es-flaws blv)")
    moe.add_argument("--moe-kl-gate-weight", type=float, default=1.0, help="weight of the gate KL (lambda)")
    moe.add_argument("--moe-balance-weight", type=float, default=0.01, help="weight of the load-balancing loss")
    moe.add_argument("--moe-flaw-weight", type=float, default=0.1,
                     help="weight of the flaw-label loss (9c) and of the flaw teacher's")
    moe.add_argument("--moe-nudge", type=float, default=0.01,
                     help="random nudge to each expert's starting layer4 (x each weight tensor's spread)")
    # against expert collapse (row cfix, EXPERIMENT_CHOICES.md 20)
    moe.add_argument("--moe-warmup-epochs", type=int, default=0,
                     help="the first N epochs train every expert at 1/4 (fixed gates), then the router takes over; "
                          "best.pt only from the epochs after")
    moe.add_argument("--moe-importance-weight", type=float, default=0.0,
                     help="weight of the importance loss (CV^2 of each expert's summed gate probability)")
    moe.add_argument("--moe-router-noise", type=float, default=0.0,
                     help="sigma of the Gaussian noise on the router's logits in training (0 = off)")
    moe.add_argument("--moe-shared-head", action="store_true",
                     help="one 2048 -> 200 layer shared by the 4 experts instead of one each")
    moe.add_argument("--moe-capacity", type=float, default=0.0,
                     help="capacity factor c >= 1: an expert takes at most c x B x 2 / 4 top-2 slots of a training "
                          "batch, the rest go to the next-ranked expert (0 = off)")
    p.add_argument("--film-settings", default="kl", choices=FILM_SETTINGS,
                   help="--model resnet50_film: kl (teacher with the settings, student without, KL) or dropout")
    p.add_argument("--per-class", type=int, default=450, help="Tiny training images per class (max 450)")
    p.add_argument("--es-limit", type=int, default=None,
                   help="small tests: use only this many ES train photos and ES-tune photos")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate for the new last layer")
    p.add_argument("--backbone-lr", type=float, default=2e-4, help="learning rate for the pretrained layers")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--p-clean", type=float, default=0.2, help="share of training images left clean")
    p.add_argument("--flaw-weights", default="uniform", choices=["uniform"],
                   help="uniform only: the old 'vizwiz' weights were counted on the VizWiz test photos")
    p.add_argument("--extra", default=None,
                   help="comma-separated extra training sets: CSVs (path, label[, role, wnid]) or synthetic runs")
    p.add_argument("--extra-n", type=int, default=0,
                   help="total extra images, split evenly over the CSVs, class-balanced (0 = all)")
    p.add_argument("--extra-root", action="append", default=[], metavar="OLD=NEW",
                   help="rewrite extra paths starting with OLD to start with NEW (repeatable)")
    p.add_argument("--extra-mode", default="none", choices=["none", "geometric"],
                   help="damage added to the extra images on the fly: none, or framing / rotation / obscured")
    p.add_argument("--no-full-tune", action="store_true", help="skip the full ES-tune check at the end")
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights (quick tests only)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-root", help="where run folders go (default: <data root>/runs/baselines)")
    args = p.parse_args(argv)
    is_moe = args.model == "moe"
    is_film = args.model == "resnet50_film"
    if not is_film and args.film_settings != "kl":
        p.error("--film-settings is for --model resnet50_film")
    moe_defaults = {a.dest: a.default for a in moe._group_actions}
    if not is_moe and any(getattr(args, k) != v for k, v in moe_defaults.items()):
        p.error("the --moe-* options are for --model moe")
    if is_moe and args.moe_gates == "fixed":
        if args.moe_flaw_labels:
            p.error("--moe-gates fixed has no router to train on flaw labels")
        args.moe_settings = "none"   # no router, so nothing reads the settings
    collapse = dict(warmup_epochs=args.moe_warmup_epochs, importance_weight=args.moe_importance_weight,
                    router_noise=args.moe_router_noise, capacity=args.moe_capacity)
    if any(v < 0 for v in collapse.values()):
        p.error("--moe-warmup-epochs, --moe-importance-weight, --moe-router-noise and --moe-capacity can't be < 0")
    if is_moe and args.moe_gates == "fixed" and (any(collapse.values()) or args.moe_shared_head):
        p.error("--moe-gates fixed has no router: no warm-up, importance loss, router noise, capacity or shared head")
    if 0 < args.moe_capacity < 1:
        p.error("--moe-capacity must be 0 (off) or >= 1: below 1 the experts can't hold every photo's 2 slots")
    if args.moe_warmup_epochs >= args.epochs:
        p.error("--moe-warmup-epochs must leave the router at least one epoch (< --epochs)")
    if args.moe_flaw_teacher:
        if args.moe_gates == "fixed" or args.moe_flaw_labels:
            p.error("--moe-flaw-teacher needs the router, and is not used with --moe-flaw-labels")
        if args.es_flaws != "blv":
            p.error("--moe-flaw-teacher teaches the ES photos' BLV flaws: it needs --es-flaws blv")
    if args.moe_flaw_routing == "hard":
        if args.moe_gates == "fixed" or args.moe_flaw_labels or args.moe_flaw_teacher:
            p.error("--moe-flaw-routing hard needs the router, and is not used with --moe-flaw-labels or "
                    "--moe-flaw-teacher")
        if args.es_flaws != "blv":
            p.error("--moe-flaw-routing hard routes by the ES photos' BLV flaws: it needs --es-flaws blv")
    if args.train_data == "vizqa" and (args.mode != "clean" or args.extra or is_moe or is_film):
        p.error("--train-data vizqa trains a plain model on the VizWiz QA photos alone: --mode clean, no --extra, "
                "no MoE / FiLM (their photos have no camera settings)")
    if args.es_flaws != "none" and args.train_data != "tiny+es":
        p.error("--es-flaws needs ES photos (--train-data tiny+es)")
    es_flaw_rates = load_rates(args.es_flaw_rates) if args.es_flaws == "blv" else None

    roots = []
    for r in args.extra_root:
        if "=" not in r:
            p.error(f"--extra-root needs OLD=NEW, got {r!r}")
        roots.append(tuple(r.split("=", 1)))
    extra_csvs = [c for c in (args.extra or "").split(",") if c]
    set_seed(args.seed)
    device = pick_device(args.device)
    data_tag = args.train_data + ("-all" if args.train_data == "tiny+es" and args.es_captures == "all" else "")
    run = args.run_name or (f"exp{args.experiment}_{args.model}_s{args.seed}" if args.experiment
                            else f"{args.model}_{data_tag}{'_blv' if es_flaw_rates else ''}"
                                 f"{'_145cls' if args.classes == 'no_vizwiz' else ''}_{args.mode}_s{args.seed}")
    if extra_csvs and not args.run_name and not args.experiment:  # never write over the runs without extras
        names = "+".join(set_name(c) for c in extra_csvs)  # different sets never share a folder
        run += f"_extra{args.extra_n or 'all'}_{names}" + ("_geo" if args.extra_mode == "geometric" else "")
    out = runs_dir(args.out_root) / run
    print(f"Run {run} on {device}", flush=True)

    # ---- the classes (--classes) ----
    allowed = class_subset(args.classes, args.index)   # None: all 200
    keep = None if allowed is None else set(allowed)

    # ---- Tiny-ImageNet ----
    train_items, hold_items = tiny_from_index(args.index)
    if keep is not None:
        train_items = [x for x in train_items if x[1] in keep]
        hold_items = [x for x in hold_items if x[1] in keep]
    if args.per_class < 450:  # smaller run: keep the first N per class
        by_class = {}
        for path, lab in train_items:
            by_class.setdefault(lab, []).append((path, lab))
        train_items = [x for lab in sorted(by_class) for x in by_class[lab][: args.per_class]]
        hold_items = hold_items[:: max(1, 450 // args.per_class)]

    train_tf, test_tf = make_transform(args.img_size, train=True), make_transform(args.img_size)
    if args.train_data == "vizqa":   # the VizWiz QA photos take Tiny's place (Tiny's held-out check stays)
        train_items, _ = vizqa_from_index(args.index)
        if keep is not None:
            train_items = [x for x in train_items if x[1] in keep]
        if args.per_class < 450:
            train_items = train_items[:: max(1, 450 // args.per_class)]
        tiny_train = TinyAugmented(train_items, "clean", train_tf, source="vizqa")
    else:
        tiny_train = TinyAugmented(train_items, args.mode, train_tf,
                                   p_clean=args.p_clean, flaw_weights=args.flaw_weights)
    hold_clean = TinyAugmented(hold_items, "clean", test_tf)
    hold_damaged = TinyAugmented(hold_items, "mixed", test_tf, p_clean=0.0, fixed=True, seed=123)

    # ---- extra pre-generated images (join the Tiny side of each batch) ----
    extra_sets = load_extra(extra_csvs, args.extra_n, args.seed, roots, args.index) if extra_csvs else []
    extra_items = [x for _, items in extra_sets for x in items]
    pool = tiny_train
    if extra_items:
        extra_ds = TinyAugmented(extra_items, "geometric" if args.extra_mode == "geometric" else "clean",
                                 train_tf, p_clean=args.p_clean, source="extra")
        pool = ConcatDataset([tiny_train, extra_ds])
    config = dict(vars(args), extra_used={c: len(items) for c, items in extra_sets}, es_flaw_rates_used=es_flaw_rates)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    # ---- ImageNet-ES ----
    es_train = None
    if args.train_data == "tiny+es":
        rows = es_rows("train", None if args.es_captures == "all" else "manual", args.index)
        if keep is not None:
            rows = rows[rows.label.isin(keep)]
        if args.es_limit:
            rows = rows.sample(n=min(args.es_limit, len(rows)), random_state=0)
        es_train = ESIndexed(rows, train_tf, flaw_rates=es_flaw_rates)
    tune_sample = es_tune_sample(index=args.index)
    tune_full = es_rows("tune", index=args.index)
    if keep is not None:
        tune_sample = tune_sample[tune_sample.label.isin(keep)].reset_index(drop=True)
        tune_full = tune_full[tune_full.label.isin(keep)].reset_index(drop=True)
    if args.es_limit:
        tune_sample = tune_sample.sample(n=min(args.es_limit, len(tune_sample)), random_state=0)
        tune_full = tune_full.sample(n=min(args.es_limit, len(tune_full)), random_state=0)

    kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)
    # One epoch = one pass of Tiny alone (not Tiny + extras), so runs with and
    # without extras train for the same number of steps.
    n_batches = len(tiny_train) // args.batch_size
    if es_train is not None:
        train_ds = TinyPlusES(pool, es_train)
        sampler = MixedBatchSampler(len(pool), len(es_train), args.batch_size,
                                    args.es_share, n_batches, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=sampler, **kw)
    elif extra_items:
        sampler = MixedBatchSampler(len(pool), 0, args.batch_size, 0.0, n_batches, seed=args.seed)
        train_loader = DataLoader(pool, batch_sampler=sampler, **kw)
    else:
        train_loader = DataLoader(tiny_train, batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, **kw)
    check = dict(batch_size=args.batch_size, **kw)
    hold_loaders = {"holdout_clean": DataLoader(hold_clean, **check),
                    "holdout_damaged": DataLoader(hold_damaged, **check)}
    tune_loader = DataLoader(ESIndexed(tune_sample, test_tf), **check)
    if keep is not None:
        print(f"Classes: the {len(keep)} VizWiz doesn't have (the 55 VizWiz classes held out)", flush=True)
    print(f"{len(tiny_train)} {'VizWiz QA' if args.train_data == 'vizqa' else 'Tiny'} training images"
          + (f" + {len(es_train)} ES training photos ({args.es_share:.0%} of each batch"
             + (", BLV flaws " + ", ".join(f"{f} {r:.3f}" for f, r in es_flaw_rates.items()) if es_flaw_rates else "")
             + ")" if es_train else "")
          + f", {len(hold_items)} Tiny held out"
          + f", {len(tune_sample)} ES-tune photos per epoch", flush=True)
    k_es = int(round(args.batch_size * args.es_share)) if es_train is not None else 0
    parts = [f"{tiny_train.source} {len(tiny_train)}"] + [f"extra {Path(c).name} {len(it)}" for c, it in extra_sets]
    if es_train is not None:
        parts.append(f"es {len(es_train)}")
    print(f"Images per source: {', '.join(parts)}. Each batch: {args.batch_size - k_es} from tiny"
          + (" + extra" if extra_items else "") + (f", {k_es} from es" if k_es else "")
          + f". Steps per epoch: {len(train_loader)}", flush=True)

    # ---- model ----
    model_kwargs = (dict(gates=args.moe_gates, nudge=args.moe_nudge, seed=args.seed,
                         **({"shared_head": True} if args.moe_shared_head else {})) if is_moe
                    else dict(seed=args.seed) if is_film else {})
    model = build_model(args.model, pretrained=not args.no_pretrained, **model_kwargs).to(device)
    print(f"{args.model}: {count_parameters(model) / 1e6:.1f}M parameters", flush=True)
    if is_moe:
        print(f"MoE: gates {args.moe_gates}, settings {args.moe_settings}, flaw labels "
              f"{'on' if args.moe_flaw_labels else 'off'}, flaw teacher {'on' if args.moe_flaw_teacher else 'off'}, "
              f"flaw routing {args.moe_flaw_routing}", flush=True)
        if args.moe_warmup_epochs or args.moe_shared_head or args.moe_importance_weight or args.moe_router_noise \
                or args.moe_capacity:
            print(f"MoE against collapse: warm-up {args.moe_warmup_epochs} epoch(s), shared head "
                  f"{'on' if args.moe_shared_head else 'off'}, balance {args.moe_balance_weight}, importance "
                  f"{args.moe_importance_weight}, router noise {args.moe_router_noise}, capacity "
                  f"{args.moe_capacity or 'off'}", flush=True)
        new = list(model.new_parameters())
    elif is_film:
        print(f"ResNet-50 + FiLM: settings {args.film_settings}", flush=True)
        new = list(model.new_parameters())
    else:
        new = list((model.classifier[-1] if hasattr(model, "classifier") else model.fc).parameters())
    new_ids = {id(q) for q in new}
    backbone = [q for q in model.parameters() if id(q) not in new_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                             {"params": new, "lr": args.lr}], weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.backbone_lr, args.lr],
                                                total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def save(path):
        torch.save({"model": args.model, "model_kwargs": model_kwargs, "state_dict": model.state_dict(),
                    "config": vars(args)}, path)

    # ---- training ----
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        warmup = is_moe and epoch <= args.moe_warmup_epochs
        if warmup:
            print(f"  epoch {epoch}: warm-up, every expert at 1/4 (no router)", flush=True)
        model.train()
        t0, total, correct, loss_sum = time.time(), 0, 0, 0.0
        routing, terms, grad_sum = RoutingStats(), {}, None
        for i, (images, labels, info) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            if is_moe:
                loss, res, parts = moe_loss(
                    model, images, labels, info, loss_fn, settings=args.moe_settings,
                    flaw_labels=args.moe_flaw_labels, kl_gate_weight=args.moe_kl_gate_weight,
                    balance_weight=args.moe_balance_weight, flaw_weight=args.moe_flaw_weight,
                    flaw_teacher=args.moe_flaw_teacher, flaw_routing=args.moe_flaw_routing, dense=warmup,
                    importance_weight=args.moe_importance_weight, router_noise=args.moe_router_noise,
                    capacity=args.moe_capacity)
                scores = res["logits"]
                routing.add(res, info)
                for k, v in parts.items():
                    terms.setdefault(k, []).append(v)
            elif is_film:
                loss, res, parts = film_loss(model, images, labels, info, loss_fn, settings=args.film_settings)
                scores = res["logits"]
                for k, v in parts.items():
                    terms.setdefault(k, []).append(v)
            else:
                scores = model(images)
                loss = loss_fn(scores, labels)
            opt.zero_grad()
            loss.backward()
            if is_moe:
                g = grad_norms(model)
                grad_sum = g if grad_sum is None else grad_sum + g
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
            if i % 50 == 0 or i == len(train_loader):
                el = time.time() - t0
                print(f"  epoch {epoch} step {i}/{len(train_loader)}  loss {loss_sum / total:.3f}  "
                      f"train acc {100 * correct / total:.1f}%  ({el:.0f}s, {el / i:.2f} s/step)", flush=True)

        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_acc": 100 * correct / total,
               "seconds": round(time.time() - t0)}
        if is_film:
            row["loss_terms"] = {k: sum(v) / len(v) for k, v in terms.items()}
        if is_moe:
            if warmup:
                row["warmup"] = True   # training at 1/4 each; the checks below already use the (untrained) router
            row["loss_terms"] = {k: sum(v) / len(v) for k, v in terms.items()}
            row["routing"] = routing.summary()
            g = (grad_sum / len(train_loader)).tolist()
            row["grad_norm"] = {n: round(v, 6) for n, v in zip([*EXPERT_NAMES, "router"], g, strict=True)}
            r = row["routing"]
            print("  expert load (top-2 slots): " + ", ".join(f"{n} {v:.1%}" for n, v in r["expert_load"].items())
                  + (f"; ES top-1 on its flaw teacher's experts {r['teacher_hit']:.1%}" if "teacher_hit" in r else ""),
                  flush=True)
        for name, loader in hold_loaders.items():
            row[name] = summarize(predict(model, loader, device, allowed_classes=allowed))["overall"]
        msg = f"epoch {epoch}: held-out clean {row['holdout_clean']:.1f}%, damaged {row['holdout_damaged']:.1f}%"
        acc, _ = es_accuracy(model, tune_loader, device, allowed)
        row["es_tune_auto"], row["es_tune_manual"] = acc.get("auto"), acc.get("manual")
        msg += f", ES-tune auto {acc.get('auto', float('nan')):.1f}%, manual {acc.get('manual', float('nan')):.1f}%"
        history.append(row)
        print(msg, flush=True)
        save(out / "model.pt")
        score = row.get("es_tune_auto")
        if score is None:  # no auto photos in the ES-tune sample (tiny --es-limit): keep the last epoch
            score = epoch
        if warmup:   # its router hasn't trained yet: never best.pt
            (out / "history.json").write_text(json.dumps(history, indent=2))
            continue
        if best is None or score > best[1]:
            best = (epoch, score)
            save(out / "best.pt")
            print(f"  new best.pt (epoch {epoch})", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    summary = {"best_epoch": best[0], "best_row": history[best[0] - 1]}
    if not args.no_full_tune:
        print(f"Full ES-tune check with best.pt ({len(tune_full)} photos) ...", flush=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"])
        acc, df = es_accuracy(model, DataLoader(ESIndexed(tune_full, test_tf), **check), device, allowed)
        summary["es_tune_full"] = acc
        summary["es_tune_full_n"] = len(tune_full)
        print(f"  full ES-tune: auto {acc.get('auto', float('nan')):.1f}%, "
              f"manual {acc.get('manual', float('nan')):.1f}%", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Saved {out / 'best.pt'} (epoch {best[0]}) and {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
