#!/bin/bash
# Generator 1 (ImageNet-ES style) on Turing:  sbatch run_gan.sh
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
nvidia-smi
python build_index.py
python -m gan.train_gan --device cuda --res 128 --batch 64 --epochs 30 --workers 8 --out runs/gan
python -m gan.eval_gan --ckpt runs/gan/last.pt
# python -m gan.generate --ckpt runs/gan/last.pt --variants 2 --settings mix --out data/synth_es
# python -m gan.generate --ckpt runs/gan/last.pt --role tune --settings mix --out data/synth_es
