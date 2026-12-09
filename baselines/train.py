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
    # a row of the experiment table (EXPERIMENT_CHOICES.md 12): run folder exp3a_resnet50_s0
    python -m baselines.train --experiment 3a --model resnet50 --mode mixed --seed 0 --extra <the 3 GAN sets>
    # the MoE (EXPERIMENT_CHOICES.md 13): row 2d, and its ablations (row 8: --moe-gates fixed; 9a: --moe-settings none;
    # 9b: --moe-settings dropout; 9c: --moe-flaw-labels)
    python -m baselines.train --experiment 2d --model moe --mode mixed --seed 0
    # plus 20,000 pre-generated images, half from each set (CSVs or synthetic run folders)
    python -m baselines.train --mode clean --extra a.csv,synthetic/gan_es_v2/gan_es_v2_pc150_p0 --extra-n 20000

Data (the fixed splits in <data root>/baselines/index/):
    training    Tiny role=train (damaged by --mode), plus with --train-data tiny+es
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
The test sets (ES-test, VizWiz) are only used by python -m baselines.test.

Each run writes <data root>/runs/baselines/<run-name>/ (run name = <model>_<train-data>_<mode>_s<seed>, where
<train-data> is tiny+es-all with the auto ES photos, tiny+es with manual only (the runs from before 2026-11-30);
with --experiment, exp<experiment>_<model>_s<seed>):
    model.pt       weights after the last epoch
    best.pt        weights from the epoch with the best ES-tune auto accuracy
    history.json   loss, held-out and ES-tune accuracy after every epoch
    summary.json   best epoch and the full ES-tune check
    config.json    the settings used, so the run can be repeated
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
    MODES,
    ESIndexed,
    MixedBatchSampler,
    TinyAugmented,
    TinyPlusES,
    collate,
    es_rows,
    es_tune_sample,
    load_extra,
    make_transform,
    tiny_from_index,
)
from .es_flaws import ES_FLAW_MODES, RATES_JSON, load_rates
from .evaluate import predict, summarize
from .models import MODELS, build_model, count_parameters
from .moe import EXPERT_NAMES, GATES, SETTINGS, RoutingStats, grad_norms, moe_loss


def es_accuracy(model, loader, device):
    """ES accuracy overall and by capture type (auto / manual)."""
    df = predict(model, loader, device)
    out = {"all": float(summarize(df)["overall"])}
    for cap, part in df.groupby("capture"):
        out[cap] = float(summarize(part)["overall"])
    return out, df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="clean", choices=MODES, help="which damage to add to the Tiny training images")
    p.add_argument("--train-data", default="tiny+es", choices=["tiny", "tiny+es"])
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
    moe.add_argument("--moe-kl-gate-weight", type=float, default=1.0, help="weight of the gate KL (lambda)")
    moe.add_argument("--moe-balance-weight", type=float, default=0.01, help="weight of the load-balancing loss")
    moe.add_argument("--moe-flaw-weight", type=float, default=0.1,
                     help="weight of the flaw-label loss (9c) and of the flaw teacher's")
    moe.add_argument("--moe-nudge", type=float, default=0.01,
                     help="random nudge to each expert's starting layer4 (x each weight tensor's spread)")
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
    moe_defaults = {a.dest: a.default for a in moe._group_actions}
    if not is_moe and any(getattr(args, k) != v for k, v in moe_defaults.items()):
        p.error("the --moe-* options are for --model moe")
    if is_moe and args.moe_gates == "fixed":
        if args.moe_flaw_labels:
            p.error("--moe-gates fixed has no router to train on flaw labels")
        args.moe_settings = "none"   # no router, so nothing reads the settings
    if args.moe_flaw_teacher:
        if args.moe_gates == "fixed" or args.moe_flaw_labels:
            p.error("--moe-flaw-teacher needs the router, and is not used with --moe-flaw-labels")
        if args.es_flaws != "blv":
            p.error("--moe-flaw-teacher teaches the ES photos' BLV flaws: it needs --es-flaws blv")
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
                            else f"{args.model}_{data_tag}{'_blv' if es_flaw_rates else ''}_{args.mode}_s{args.seed}")
    if extra_csvs and not args.run_name and not args.experiment:  # never write over the runs without extras
        names = "+".join(set_name(c) for c in extra_csvs)  # different sets never share a folder
        run += f"_extra{args.extra_n or 'all'}_{names}" + ("_geo" if args.extra_mode == "geometric" else "")
    out = runs_dir(args.out_root) / run
    print(f"Run {run} on {device}", flush=True)

    # ---- Tiny-ImageNet ----
    train_items, hold_items = tiny_from_index(args.index)
    if args.per_class < 450:  # smaller run: keep the first N per class
        by_class = {}
        for path, lab in train_items:
            by_class.setdefault(lab, []).append((path, lab))
        train_items = [x for lab in sorted(by_class) for x in by_class[lab][: args.per_class]]
        hold_items = hold_items[:: max(1, 450 // args.per_class)]

    train_tf, test_tf = make_transform(args.img_size, train=True), make_transform(args.img_size)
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
        if args.es_limit:
            rows = rows.sample(n=min(args.es_limit, len(rows)), random_state=0)
        es_train = ESIndexed(rows, train_tf, flaw_rates=es_flaw_rates)
    tune_sample = es_tune_sample(index=args.index)
    tune_full = es_rows("tune", index=args.index)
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
    print(f"{len(tiny_train)} Tiny training images"
          + (f" + {len(es_train)} ES training photos ({args.es_share:.0%} of each batch"
             + (", BLV flaws " + ", ".join(f"{f} {r:.3f}" for f, r in es_flaw_rates.items()) if es_flaw_rates else "")
             + ")" if es_train else "")
          + f", {len(hold_items)} Tiny held out"
          + f", {len(tune_sample)} ES-tune photos per epoch", flush=True)
    k_es = int(round(args.batch_size * args.es_share)) if es_train is not None else 0
    parts = [f"tiny {len(tiny_train)}"] + [f"extra {Path(c).name} {len(it)}" for c, it in extra_sets]
    if es_train is not None:
        parts.append(f"es {len(es_train)}")
    print(f"Images per source: {', '.join(parts)}. Each batch: {args.batch_size - k_es} from tiny"
          + (" + extra" if extra_items else "") + (f", {k_es} from es" if k_es else "")
          + f". Steps per epoch: {len(train_loader)}", flush=True)

    # ---- model ----
    model_kwargs = dict(gates=args.moe_gates, nudge=args.moe_nudge, seed=args.seed) if is_moe else {}
    model = build_model(args.model, pretrained=not args.no_pretrained, **model_kwargs).to(device)
    print(f"{args.model}: {count_parameters(model) / 1e6:.1f}M parameters", flush=True)
    if is_moe:
        print(f"MoE: gates {args.moe_gates}, settings {args.moe_settings}, flaw labels "
              f"{'on' if args.moe_flaw_labels else 'off'}, flaw teacher {'on' if args.moe_flaw_teacher else 'off'}",
              flush=True)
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
                    flaw_teacher=args.moe_flaw_teacher)
                scores = res["logits"]
                routing.add(res, info)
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
        if is_moe:
            row["loss_terms"] = {k: sum(v) / len(v) for k, v in terms.items()}
            row["routing"] = routing.summary()
            g = (grad_sum / len(train_loader)).tolist()
            row["grad_norm"] = {n: round(v, 6) for n, v in zip([*EXPERT_NAMES, "router"], g, strict=True)}
            r = row["routing"]
            print("  expert load (top-2 slots): " + ", ".join(f"{n} {v:.1%}" for n, v in r["expert_load"].items())
                  + (f"; ES top-1 on its flaw teacher's experts {r['teacher_hit']:.1%}" if "teacher_hit" in r else ""),
                  flush=True)
        for name, loader in hold_loaders.items():
            row[name] = summarize(predict(model, loader, device))["overall"]
        msg = f"epoch {epoch}: held-out clean {row['holdout_clean']:.1f}%, damaged {row['holdout_damaged']:.1f}%"
        acc, _ = es_accuracy(model, tune_loader, device)
        row["es_tune_auto"], row["es_tune_manual"] = acc.get("auto"), acc.get("manual")
        msg += f", ES-tune auto {acc.get('auto', float('nan')):.1f}%, manual {acc.get('manual', float('nan')):.1f}%"
        history.append(row)
        print(msg, flush=True)
        save(out / "model.pt")
        score = row.get("es_tune_auto")
        if score is None:  # no auto photos in the ES-tune sample (tiny --es-limit): keep the last epoch
            score = epoch
        if best is None or score > best[1]:
            best = (epoch, score)
            save(out / "best.pt")
            print(f"  new best.pt (epoch {epoch})", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    summary = {"best_epoch": best[0], "best_row": history[best[0] - 1]}
    if not args.no_full_tune:
        print(f"Full ES-tune check with best.pt ({len(tune_full)} photos) ...", flush=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"])
        acc, df = es_accuracy(model, DataLoader(ESIndexed(tune_full, test_tf), **check), device)
        summary["es_tune_full"] = acc
        summary["es_tune_full_n"] = len(tune_full)
        print(f"  full ES-tune: auto {acc.get('auto', float('nan')):.1f}%, "
              f"manual {acc.get('manual', float('nan')):.1f}%", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Saved {out / 'best.pt'} (epoch {best[0]}) and {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
