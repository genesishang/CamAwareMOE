#!/bin/bash
# Plain classifier on real data + optional synthetic data, on Turing.
#   NAME=resnet50_real sbatch run_cls.sh
#   NAME=resnet50_gan EXTRA=data/synth_es_manual/index_train.csv,data/synth_es_auto/index_train.csv,data/synth_vizwiz/index_train.csv sbatch run_cls.sh
#   NAME=resnet50_tinyonly REAL=tiny sbatch run_cls.sh        (clean Tiny only)
#   (variables set before sbatch are passed to the job; VIZWIZ_TEST=<csv> adds VizWiz scoring)
#   (ARCH=mobilenet_v3_large to switch backbone; SEED=1,2 for repeats)
#SBATCH -p turday
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -J cls
#SBATCH -o logs/%x_%j.out
set -e
cd $HOME/CamAwareMOE/camera-moe
source $HOME/CamAwareMOE/.venv/bin/activate
export ES_ROOT=$HOME/camawaremoe_data/ImageNet-ES
export TINY_ROOT=$HOME/camawaremoe_data/tiny-imagenet-200
ARCH=${ARCH:-resnet50}
SEED=${SEED:-0}
EXTRA=${EXTRA:-}
EXTRA_N=${EXTRA_N:-90000}
REAL=${REAL:-tiny,es}
VIZWIZ_TEST=${VIZWIZ_TEST:-}
NAME=${NAME:?set NAME, e.g. resnet50_real}
nvidia-smi
python -m classify.train_classifier --arch $ARCH --seed $SEED --epochs 10 --batch 128 --workers 8 \
    --real $REAL --extra "$EXTRA" --extra-n $EXTRA_N --vizwiz-test "$VIZWIZ_TEST" --out runs/cls/${NAME}_seed${SEED}
