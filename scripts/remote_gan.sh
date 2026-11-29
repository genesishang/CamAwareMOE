#!/bin/bash
# The GAN pipeline (scripts/gan_pipeline.sh) for one config, meant to be started inside tmux (the remote
# terminal UI's GANs menu does this, in session 'gan'). The tmux window stays open afterwards so the
# outcome can be read. Re-running resumes: a finished model isn't retrained, images on disk are kept.
# Usage: scripts/remote_gan.sh [--force] [--train-only] CONFIG
cd "$(dirname "$0")/.." || exit 1
bash scripts/gan_pipeline.sh "$@"
status=$?

echo
if [ $status -eq 0 ]; then
  echo "GAN run finished. GANs → Results (in the remote UI) copies the sample grids and scores to your Mac;"
  echo "Download (g) → Custom path copies the images."
else
  echo "GAN run ended with exit code $status (see above). Run all steps again to resume from the failed step."
fi
echo "This tmux window stays open. Type exit to close it."
exec bash
