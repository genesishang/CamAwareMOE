#!/bin/bash
# Generator 2 (VizWiz style) on Turing:  sbatch run_cyclegan.sh
#SBATCH -p turday
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -o logs/%x_%j.out
set -e
cd $HOME/CamAwareMOE/camera-moe
source $HOME/CamAwareMOE/.venv/bin/activate
export TINY_ROOT=$HOME/camawaremoe_data/tiny-imagenet-200
export ES_ROOT=$HOME/camawaremoe_data/ImageNet-ES
export VIZWIZ_ROOT=$HOME/camawaremoe_data/VizWiz
export VIZWIZ_EXCLUDE=$HOME/camawaremoe_data/VizWiz/classification_gt.json
nvidia-smi
python build_index.py
python -m gan.vizwiz_data
python -m gan.train_cyclegan --device cuda --res 128 --batch 8 --steps 40000 --identity 1 --workers 8 --out runs/cyclegan_v2
# python -m gan.generate_vizwiz --ckpt runs/cyclegan_v2/last.pt --out data/synth_vizwiz
# python -m gan.generate_vizwiz --ckpt runs/cyclegan_v2/last.pt --role tune --out data/synth_vizwiz
