#!/bin/bash
# Sri's dataset realism report (baselines.realism_report) on the server, start to finish. Run from the repo root,
# after scripts/sync_to_remote.sh from the laptop, in tmux:
#
#     tmux new -s realism 'bash scripts/remote_realism.sh; exec bash'
#
# 1. uv sync --extra calibrate; the data root
# 2. Genesis's GAN checkpoints (copied to the repo root: cyclegan_v1_last.pt, gan1_v2_last.pt; CYCLEGAN_PT=... /
#    GAN1_PT=... for others): shows their keys, stops unless they hold "D_B" / "D", and puts them in
#    <data root>/synthetic/cyclegan_vizwiz_v1/model/last.pt and synthetic/gan_es_v2/model/last.pt. Genesis's training
#    code keeps its settings in "args", the report reads "train" (train.res): the placed copy gets train = {res:
#    args.res} added, nothing else changes (the files in the repo root stay as they are), with genesis_checkpoint.json
#    beside it. A last.pt already there is never overwritten: the script stops (the same checkpoint: carries on),
#    unless REPLACE=1, which first moves the old one aside to last.pt.bak_<time>. Then checks the report can load both.
# 3. baselines.collect (the accuracy table), then the quick test (--n 200): stops unless both discriminator AUC
#    columns have numbers
# 4. the full report, timed, logged to realism_report.log
# 5. ~/realism_report.zip of runs/baselines/realism_report/ without features/; prints the main table, the skipped
#    sets and the total time
# Nothing is deleted. Any failure stops the script.
set -euo pipefail
cd "$(dirname "$0")/.."
CYCLEGAN_PT=${CYCLEGAN_PT:-$PWD/cyclegan_v1_last.pt}
GAN1_PT=${GAN1_PT:-$PWD/gan1_v2_last.pt}
WORKERS=${WORKERS:-16}
step() { printf '\n==== %s  (%s)\n' "$1" "$(date '+%F %T')"; }

step "1. uv sync --extra calibrate"
uv sync --extra calibrate
DATA=$(uv run python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
OUT="$DATA/runs/baselines/realism_report"
echo "data root: $DATA"

step "2. Genesis's GAN checkpoints"
REPLACE=${REPLACE:-0} uv run python - "$DATA" "$CYCLEGAN_PT" "$GAN1_PT" <<'EOF'
import json
import os
import sys
import time
from pathlib import Path

import torch

data, cyclegan_pt, gan1_pt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
# source, the discriminator the report needs, run folder, report key, GAN config
JOBS = [(cyclegan_pt, "D_B", "cyclegan_vizwiz_v1", "d_b", "configs/generate/cyclegan_vizwiz.yaml"),
        (gan1_pt, "D", "gan_es_v2", "d_gan1", "configs/generate/gan_es_v2.yaml")]


def stop(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def same(a, b):
    """Same checkpoint: the same keys, and every weight equal."""
    if set(a) != set(b):
        return False
    for k in a:
        if isinstance(a[k], dict) and all(torch.is_tensor(v) for v in a[k].values()):
            if a[k].keys() != b[k].keys() or not all(torch.equal(a[k][n], b[k][n]) for n in a[k]):
                return False
        elif a[k] != b[k]:
            return False
    return True


# Check both before placing either. Loaded as the report loads them (weights_only=True).
ready = []
for src, need, run, key, config in JOBS:
    ck = torch.load(src, map_location="cpu", weights_only=True)
    print(f"{src}\n  keys: {sorted(ck)}")
    if need not in ck:
        stop(f"{src} has no {need!r}")
    if "train" in ck:
        print(f"  train res: {ck['train'].get('res')} (as our GAN code saves it: copied as it is)")
        added = None
    elif isinstance(ck.get("args"), dict) and "res" in ck["args"]:
        # Genesis's training code keeps its settings in "args"; the report reads train.res. Only that is added.
        added = {"res": int(ck["args"]["res"])}
        ck["train"] = added
        print(f"  no 'train': adding train = {added} from args.res; nothing else changes")
    else:
        stop(f"{src} has neither 'train' nor args.res: the report can't tell its image size")
    ready.append((src, ck, added, data / "synthetic" / run / "model" / "last.pt", key, config))

for src, ck, added, dst, key, config in ready:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if same(torch.load(dst, map_location="cpu", weights_only=True), ck):
            print(f"{dst}: already this checkpoint")
            continue
        if os.environ.get("REPLACE") != "1":
            st = dst.stat()
            print(f"{dst}: {st.st_size:,} bytes, {time.strftime('%F %T', time.localtime(st.st_mtime))}")
            stop(f"{dst} is already there and is a different checkpoint. Not overwritten. Rerun with REPLACE=1 "
                 "to move it aside (to last.pt.bak_<time>) and put Genesis's there.")
        bak = dst.with_name(f"last.pt.bak_{time.strftime('%Y%m%d_%H%M%S')}")
        dst.rename(bak)
        print(f"moved the old {dst} aside to {bak.name}")
    tmp = dst.with_name("last.pt.tmp")
    torch.save(ck, tmp)
    tmp.rename(dst)
    note = dst.with_name("genesis_checkpoint.json")   # not train_done.json: generate / train would take it as ours
    note.write_text(json.dumps({"source": str(src), "placed": time.strftime("%F %T"), "added_keys": {"train": added}
                                if added else {}, "why": "Genesis's GAN checkpoint, for baselines.realism_report's "
                                "discriminator AUC"}, indent=2) + "\n")
    print(f"{src} -> {dst}" + (f" (train = {added} added)" if added else ""))

# As the report will load them: a string here is the n/a the report would print.
from baselines.realism_report import load_discriminator
for *_, key, config in ready:
    d = load_discriminator(key, config, "cpu")
    if isinstance(d, str):
        stop(f"the report can't load {key}: {d}")
    print(f"{key}: the report loads it (res {d['res']}, {d['path']})")
EOF

step "3. baselines.collect"
uv run python -m baselines.collect

step "3. quick test (--n 200)"
uv run python -m baselines.realism_report --workers "$WORKERS" --n 200 --skip-missing
main_table() { awk '/^## /{on = /^## Against/} on' "$OUT/report.md"; }   # the "## Against ..." tables
main_table
if grep -En 'n/a \((no checkpoint|could not load|config )' "$OUT/report.md"; then
    echo "STOP: a discriminator AUC column is n/a (above). Full run not started."
    exit 1
fi
echo "Both discriminator AUC columns have numbers."

step "4. full run (log: $PWD/realism_report.log)"
t0=$(date +%s)
uv run python -m baselines.realism_report --workers "$WORKERS" --skip-missing 2>&1 | tee realism_report.log
t1=$(date +%s)
total=$(printf '%dh %02dm %02ds' $(( (t1 - t0) / 3600 )) $(( (t1 - t0) % 3600 / 60 )) $(( (t1 - t0) % 60 )))

step "5. zip"
ZIP="$HOME/realism_report.zip"
[ -e "$ZIP" ] && mv -n "$ZIP" "$ZIP.bak_$(date +%Y%m%d_%H%M%S)"
(cd "$OUT/.." && zip -qr "$ZIP" realism_report -x 'realism_report/features/*')
ls -la "$ZIP"

step "Main table (report.md)"
main_table
step "Skipped sets (README.md)"
grep -A20 -E '^(Skipped|Nothing skipped)' "$OUT/README.md" | awk 'NR>1 && /^$/ && seen {exit} /^- /{seen=1} {print}'
step "Done"
echo "full run: $total"
echo "zip: $ZIP"
