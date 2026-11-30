#!/bin/sh
# Copy the code to the Linux / RTX 5090 machine, into ~/diffusion of the given user.
# Data and .venv are not copied. Once the repo is on GitHub, use `git pull` there instead.
# Usage: scripts/sync_to_remote.sh USER HOST        (add -n at the end for a dry run)
set -e
if [ -z "$1" ] || [ -z "$2" ]; then
  echo "Usage: $0 USER HOST [-n]" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
# From data/, only what's in git is copied: the READMEs and ImageNet-ES's settings tables
# (anchored /data rules; -m skips emptied folders).
rsync -avm $3 -e 'ssh -p 8092' --exclude '__pycache__' --exclude '.DS_Store' \
  --include '/data/' --include '/data/**/' --include '/data/**/README.md' \
  --include '/data/imagenet_es/settings/*.csv' --exclude '/data/**' \
  pyproject.toml uv.lock .python-version README.md src generation baselines configs scripts tests data \
  "$1@$2:diffusion/"
# rsync never deletes, so code that moved leaves an old copy behind; remove it (not on a dry run).
# src/camawaremoe/generation moved to generation/ and would otherwise still run the old code.
if [ "$3" != "-n" ]; then
  ssh -p 8092 "$1@$2" 'rm -rf diffusion/src/camawaremoe/generation'
fi
