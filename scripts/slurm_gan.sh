#!/bin/bash
# The whole GAN pipeline (scripts/gan_pipeline.sh) as a SLURM job on Turing. From the repo root:
#   sbatch scripts/slurm_gan.sh configs/generate/gan_es_v2.yaml
#   sbatch scripts/slurm_gan.sh configs/generate/cyclegan_vizwiz.yaml
#   sbatch scripts/slurm_gan.sh --train-only configs/generate/gan_es_v2.yaml   # train + checks, no images yet
# Check with squeue -u $USER; the log is slurm-<job name>-<job id>.out in the repo root.
# Turing's driver supports CUDA 12.7, older than the cu132 PyTorch uv sync installs, so set up the
# venv there once with: uv sync && uv pip install --reinstall torch torchvision \
#   --index-url https://download.pytorch.org/whl/cu126
# Mixed precision is automatic (float16 with loss scaling on its Quadro RTX 8000).
#SBATCH -p turday
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -o slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export CAMAWAREMOE_DATA_ROOT="${CAMAWAREMOE_DATA_ROOT:-$HOME/camawaremoe_data}"
nvidia-smi
[ $# -eq 0 ] && set -- configs/generate/gan_es_v2.yaml
PY=python scripts/gan_pipeline.sh "$@"
