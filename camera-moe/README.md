# Camera-aware MoE: synthetic data with GANs

Two generators make extra training data from clean Tiny-ImageNet images:

| | Generator 1: ImageNet-ES style | Generator 2: VizWiz style |
|---|---|---|
| Learns from | **Paired** data: clean original -> real camera photo, with settings | **Unpaired** data: clean Tiny-ImageNet images and real VizWiz photos |
| Method | Conditional GAN (pix2pix-style), settings enter every layer | CycleGAN |
| Output | Camera-style photos **with known settings** (or auto-exposure style) | BLV-style photos, **no settings** |
| Answers | Does more data with settings help the router? | Does BLV-like synthetic data help on real BLV photos? |

A realism probe (a small classifier that tries to tell real from synthetic) scores both on
the same footing.

## Layout

```
config.py                paths (edit, or set ES_ROOT / TINY_ROOT / VIZWIZ_ROOT / VIZWIZ_EXCLUDE / INDEX_DIR)
meta.py                  settings grid lookup (param_k -> ISO/shutter/aperture), encoding, metadata dropout
build_index.py           CSV of every ImageNet-ES and Tiny-ImageNet image: label, scene, role, settings
gan/
  check_pairs.py         sanity check: which light folder is "on", do photos line up with originals
  data.py, amp.py        ImageNet-ES pairs + conditions; mixed precision for any device
  models.py              generator 1 (U-Net + FiLM, PatchGAN) and generator 2 (CycleGAN) networks
  train_gan.py           train generator 1
  eval_gan.py            generator 1 vs. real photos of held-out scenes, setting by setting
  generate.py            generator 1 -> data/synth_es  (+ CSV with settings)
  vizwiz_data.py         VizWiz photo pool with the 8,900 classification test photos removed
  train_cyclegan.py      train generator 2
  generate_vizwiz.py     generator 2 -> data/synth_vizwiz  (+ CSV)
  realism_probe.py       real vs. synthetic classifier test (AUC ~0.5 = realistic)
run_gan.sh, run_cyclegan.sh   SLURM jobs for Turing
tests/smoke_test.sh      whole pipeline on fake data (~3 min on CPU)
```

## Setup

```bash
pip install torch torchvision pandas pillow numpy
pip install "torchmetrics[image]"      # optional: FID/KID in eval_gan.py
bash tests/smoke_test.sh               # should end with "smoke test passed"
```

On Turing (driver supports CUDA 12.7): install PyTorch with
`pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu126`.
Mixed precision is automatic: bfloat16 on newer GPUs, float16 with loss scaling on Turing's
Quadro RTX 8000, float32 on Mac (`--device mps`) and CPU.

## Data paths

```bash
export ES_ROOT=.../ImageNet-ES                  # contains es-val/, es-test/
export TINY_ROOT=.../tiny-imagenet-200          # contains wnids.txt, train/
export VIZWIZ_ROOT=.../VizWiz                   # all VizWiz images, any subfolders
export VIZWIZ_EXCLUDE=.../classification_gt.json,.../annotations.json   # the 8,900 test photos
```

`gan.vizwiz_data` refuses to run without `VIZWIZ_EXCLUDE`, and warns if fewer than about
8,900 filenames are excluded.

## Run order

```bash
python build_index.py          # 102,400 manual + 8,000 auto train pairs; 800/200/1,000 scenes
python -m gan.check_pairs      # runs/check_pairs.png; l1 = lights on (measured)

# Generator 1
python -m gan.train_gan --res 128 --batch 64 --epochs 30
python -m gan.eval_gan --ckpt runs/gan/last.pt
python -m gan.generate --ckpt runs/gan/last.pt --variants 2 --settings mix --out data/synth_es
python -m gan.generate --ckpt runs/gan/last.pt --role tune --out data/synth_es

# Generator 2
python -m gan.vizwiz_data
python -m gan.train_cyclegan --res 128 --batch 8 --steps 40000
python -m gan.generate_vizwiz --ckpt runs/cyclegan/last.pt --out data/synth_vizwiz
python -m gan.generate_vizwiz --ckpt runs/cyclegan/last.pt --role tune --out data/synth_vizwiz

# Realism of each
python -m gan.realism_probe --real data/index/imagenet_es.csv --real-query "role == 'tune'" \
    --fake data/synth_es/index_tune.csv
python -m gan.realism_probe --real data/index/vizwiz_pool.csv --real-query "role == 'tune'" \
    --fake data/synth_vizwiz/index_tune.csv
```

On Turing, submit from inside `camera-moe/` (the job logs go to `logs/`):
`sbatch run_gan.sh` and `sbatch run_cyclegan.sh`; check with `squeue -u $USER`.

## Details worth knowing

**Generator 1 conditions.** Manual photos: the 5 encoded settings + auto flag 0. Auto-exposure
photos: zeros except the light code + auto flag 1. Auto-exposure pairs are only 8% of the data,
so they are sampled 4x more often (`--auto-weight`). `generate --settings mix` makes 25%
auto-exposure-style images (no settings recorded) and 75% at the 64 training settings
(settings recorded); `uniform` samples settings continuously within the training range.

**Generator 2.** The cycle loss (clean -> VizWiz -> clean returns the original) keeps the object,
so the class label stays valid. It learns VizWiz's lighting, blur, noise and color, but it
cannot learn framing problems (cropped or off-center objects) well, because those change the
image layout that the cycle loss protects.

**Leakage rules.** Generator 1 trains only on the 800 training scenes; test scenes are refused.
Generator 2 never sees the VizWiz-Classification photos (removed by filename). Only Tiny-ImageNet's
training set is used (ImageNet-ES scenes come from its validation split).

**Realism probe.** Both sets get identical resizing and JPEG re-encoding so the probe can't win
on file format alone. Report AUC; it can still pick up content differences (ImageNet-ES scenes
vs. Tiny-ImageNet images), so compare methods against each other rather than reading one
number in isolation.

**Expected time on the Quadro RTX 8000** (rough): generator 1 about 2–4 min per epoch at 128 px;
generator 2 about 4–8 hours for 40,000 steps. Time one run and adjust.

## Outputs

`data/synth_es/index_{train,tune}.csv` and `data/synth_vizwiz/index_{train,tune}.csv` list every
synthetic image with its class (and settings for generator 1). The classifier code reads these
alongside the real data.
