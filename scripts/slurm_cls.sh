#!/bin/bash
# The plain classifier (python -m baselines.classifier) as a SLURM job on Turing. From the repo root:
#   sbatch scripts/slurm_cls.sh                                         # ResNet-50 on Tiny + ES, seed 0
#   sbatch scripts/slurm_cls.sh --extra synthetic/diff_es_pc150_p0,synthetic/diff_es_pc150_p1,synthetic/diff_vizwiz_pc150_p2 --extra-n 90000
#   sbatch scripts/slurm_cls.sh --real tiny                             # clean Tiny only
#   sbatch scripts/slurm_cls.sh --arch mobilenet_v3_large --seed 1
# Any baselines.classifier option can be added; the run folder is named after them
# (<data root>/runs/baselines/cls/...) unless --out is given. Needs the index (python -m baselines.index).
# Check with squeue -u $USER; the log is slurm-<job name>-<job id>.out in the repo root.
# Set up the venv as scripts/slurm_gan.sh says (Turing's driver needs the cu126 PyTorch).
#SBATCH -p turday
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -J cls
#SBATCH -o slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export CAMAWAREMOE_DATA_ROOT="${CAMAWAREMOE_DATA_ROOT:-$HOME/camawaremoe_data}"
nvidia-smi
python -m baselines.classifier --epochs 10 --batch 128 --workers 8 "$@"
