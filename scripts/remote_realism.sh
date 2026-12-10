#!/bin/bash
# Sri's dataset realism report (baselines.realism_report) on the server, start to finish. Run from the repo root,
# after scripts/sync_to_remote.sh from the laptop, in tmux:
#
#     tmux new -s realism 'bash scripts/remote_realism.sh; exec bash'
#
# 1. uv sync --extra calibrate; the data root
# 2. Genesis's GAN checkpoints (copied to the repo root: cyclegan_v1_last.pt, gan1_v2_last.pt; CYCLEGAN_PT=... /
#    GAN1_PT=... for others): shows their keys, stops unless they hold "D_B" / "D", and copies them to
#    <data root>/synthetic/cyclegan_vizwiz_v1/model/last.pt and synthetic/gan_es_v2/model/last.pt. A last.pt already
#    there is never overwritten: the script stops (same file: carries on), unless REPLACE=1, which first moves the
#    old one aside to last.pt.bak_<time>.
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
# The keys as the report loads them (weights_only=True): a file that fails here would give n/a there too.
uv run python - "$CYCLEGAN_PT" D_B "$GAN1_PT" D <<'EOF'
import sys
import torch
bad = False
for path, need in zip(sys.argv[1::2], sys.argv[2::2]):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    keys = sorted(ck.keys())
    print(f"{path}\n  keys: {keys}")
    for k in (need, "train"):
        if k not in ck:
            print(f"  MISSING {k!r}")
            bad = True
    if "train" in ck:
        print(f"  train res: {ck['train'].get('res')}")
sys.exit(1 if bad else 0)
EOF
place() {  # source, run folder: copy source to <data root>/synthetic/<run>/model/last.pt, never over another file
    local src="$1" dst="$DATA/synthetic/$2/model/last.pt"
    mkdir -p "$(dirname "$dst")"
    if [ -e "$dst" ]; then
        if cmp -s "$src" "$dst"; then
            echo "$dst: already this file"
            return
        fi
        if [ "${REPLACE:-0}" != 1 ]; then
            ls -la "$dst"
            echo "STOP: $dst is already there and is a different file. Not overwritten."
            echo "Rerun with REPLACE=1 to move it aside (to last.pt.bak_<time>) and put $src there."
            exit 1
        fi
        mv -n "$dst" "$dst.bak_$(date +%Y%m%d_%H%M%S)"
        echo "moved the old $dst aside"
    fi
    cp -n "$src" "$dst"
    echo "$src -> $dst"
}
place "$CYCLEGAN_PT" cyclegan_vizwiz_v1
place "$GAN1_PT" gan_es_v2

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
