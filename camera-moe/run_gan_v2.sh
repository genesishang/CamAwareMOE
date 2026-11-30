#!/bin/bash
#SBATCH -p turday
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -o logs/%x_%j.out
set -e
cd $HOME/CamAwareMOE/camera-moe
source $HOME/CamAwareMOE/.venv/bin/activate
export ES_ROOT=$HOME/camawaremoe_data/ImageNet-ES
export TINY_ROOT=$HOME/camawaremoe_data/tiny-imagenet-200
OUT=runs/gan_v2
nvidia-smi
python -m gan.train_gan --device cuda --res 128 --batch 64 --epochs 12 --snapshot-every 4 --workers 8 --out $OUT
python -m gan.eval_gan --ckpt $OUT/last.pt
for ck in $OUT/G_epoch*.pt; do
  echo "== $ck =="
  python -m gan.extra_checks --ckpt $ck --n 3000
done
