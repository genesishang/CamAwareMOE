#!/usr/bin/env bash
# End-to-end check on fake data: index -> pair check -> both generators -> evaluation -> realism probe.
# Runs on CPU in a few minutes. Run from the repo root.
set -euo pipefail
export PYTHONPATH=.
export ES_ROOT=tests/dummy/ImageNet-ES TINY_ROOT=tests/dummy/tiny-imagenet-200 INDEX_DIR=tests/dummy/index
export VIZWIZ_ROOT=tests/dummy/VizWiz VIZWIZ_EXCLUDE=tests/dummy/classification_gt.json
D=tests/dummy
python tests/make_dummy_data.py
python build_index.py
python -m gan.check_pairs --res 32 --n 4 --out $D/check_pairs.png

echo "== generator 1: ImageNet-ES style =="
python -m gan.train_gan --res 32 --batch 16 --epochs 1 --max-steps 20 --workers 0 --sample-every 10 --out $D/gan
python -m gan.eval_gan --ckpt $D/gan/last.pt --batch 64 --workers 0 --limit 256
python -m gan.generate --ckpt $D/gan/last.pt --variants 2 --batch 16 --out $D/synth_es
python -m gan.generate --ckpt $D/gan/last.pt --role tune --batch 16 --out $D/synth_es

echo "== generator 2: VizWiz style =="
python -m gan.vizwiz_data
python -m gan.train_cyclegan --res 32 --batch 4 --steps 10 --workers 0 --sample-every 5 --save-every 10 --out $D/cyclegan
python -m gan.generate_vizwiz --ckpt $D/cyclegan/last.pt --batch 16 --out $D/synth_vizwiz
python -m gan.generate_vizwiz --ckpt $D/cyclegan/last.pt --role tune --batch 16 --out $D/synth_vizwiz

echo "== realism probe =="
python -m gan.realism_probe --real $D/index/imagenet_es.csv --real-query "role == 'tune'" \
    --fake $D/synth_es/index_train.csv --n 100 --epochs 1 --workers 0
python -m gan.realism_probe --real $D/index/vizwiz_pool.csv --fake $D/synth_vizwiz/index_train.csv \
    --n 40 --epochs 1 --workers 0
echo "smoke test passed"
