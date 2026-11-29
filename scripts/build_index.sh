#!/usr/bin/env bash
# Build the team's split index (data/index/*.csv) with Genesis's build_index.py,
# without copying his code: it runs from a git worktree of his branch.
#
#     bash scripts/build_index.sh
#
# Needs: data/imagenet-es-256/ImageNet-ES (scripts/download_es_subset.py) and
# data/tiny-imagenet-200. Expect 800 / 200 / 1,000 scenes (train / tune / test)
# and 90,000 / 10,000 Tiny images (train / tune).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
WT="${GENESIS_WORKTREE:-$REPO/../genesis-gan}"

if [ ! -d "$WT/camera-moe" ]; then
    git fetch origin genesis-gan
    git worktree add --detach "$WT" origin/genesis-gan
fi
PY="$REPO/.venv/bin/python"; [ -x "$PY" ] || PY=python

cd "$WT/camera-moe"
ES_ROOT="$REPO/data/imagenet-es-256/ImageNet-ES" \
TINY_ROOT="$REPO/data/tiny-imagenet-200" \
INDEX_DIR="$REPO/data/index" \
    "$PY" build_index.py
