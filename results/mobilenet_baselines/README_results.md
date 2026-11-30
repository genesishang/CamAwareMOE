# MobileNetV3 baselines: results

Branch `mobilenet-baselines`, runs finished 2026-11-29. Model: MobileNetV3-Large (ImageNet-pretrained), fine-tuned to the 200 Tiny-ImageNet classes. Splits: the team index (built then with Genesis's `camera-moe/build_index.py`, now `python -m baselines.index`), on the 256 px ImageNet-ES copies.

> **Since the merge into main (2026-11-29):** the code moved to `baselines/` (`python -m baselines.train`, `.test`, `.collect`, `.calibrate`; `scripts/baselines_plan.sh` runs the plan) and runs go to `<data root>/runs/baselines/`. The index now also leaves out es-val photos of scenes es-test also has (EXPERIMENT_CHOICES.md 10.2); these runs were made before that, so their ES-test numbers may include a few scenes seen in training, and the table no longer matches the code exactly. It stays as it is until the plan is re-run. The old Tiny-only rows can't be reproduced any more (`--split old` was removed). Paths below such as `results/logs/` and `results/tiny_only_sample100/` were on the machine that ran them.

## Results

All numbers are % correct. Where there are three seeds (0, 1, 2), they are shown as mean ± standard deviation.

| Training data | Mode | Seeds | Tiny held-out clean | Tiny held-out damaged | ES-tune auto | ES-test auto (10,000) | ES-test manual (54,000) | VizWiz (2,397) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| none (pretrained only) | – | – | – | – | 35.9 | 37.7 | 53.7 | **49.4** |
| Tiny + ES | clean | 0,1,2 | **77.4 ± 0.4** | 54.1 ± 0.5 | 50.1 ± 0.6 | 50.7 ± 0.8 | **57.0 ± 0.5** | 42.4 ± 0.4 |
| Tiny + ES | mixed | 0,1,2 | 76.1 ± 0.1 | **63.8 ± 0.3** | 46.4 ± 0.2 | **51.6 ± 0.4** | 56.8 ± 0.4 | 41.7 ± 0.4 |
| Tiny + ES | flaws | 0,1,2 | 74.7 ± 1.0 | 62.0 ± 1.3 | 49.0 ± 1.1 | 50.3 ± 0.7 | 56.1 ± 0.3 | 40.4 ± 0.9 |
| Tiny + ES | camera | 0,1,2 | 76.8 ± 0.0 | 57.7 ± 0.1 | 49.3 ± 1.1 | 51.2 ± 0.8 | **57.0 ± 0.3** | 41.4 ± 0.5 |
| Tiny only (old split) | clean | 0 | 78.6* | 47.0* | 8.1 | 10.2 | – | 34.3 |
| Tiny only (old split) | mixed | 0 | 77.2* | 64.0* | 14.9 | 15.2 | – | 34.6 |
| Tiny only (old split) | flaws | 0 | 76.9* | 62.8* | 15.6 | 17.4 | – | 34.3 |
| Tiny only (old split) | camera | 0 | 77.6* | 59.9* | 17.2 | 17.6 | – | 36.0 |

\* These are on the old held-out split (my own 450/50 split), with the old camera constants, so they can't be compared directly with the rows above.

The old Tiny-only models were not run on ES-test manual; only pretrained-only and the Tiny + ES models were. The same numbers are in [baseline_results.md](baseline_results.md) and [baseline_results.csv](baseline_results.csv). A per-seed version (`results/baseline_runs.csv`) is kept locally and not in the repo.

## What each model was trained on

- **Pretrained only:** no fine-tuning. The ImageNet-1K model, with predictions limited to the 200 Tiny classes.
- **Tiny + ES** (12 models: 4 modes × 3 seeds):
  - **Tiny-ImageNet:** role `train`, 90,000 images (450 per class). Damage depends on the mode, and 20% of images are left clean in every mode except `clean`:
    - `clean`: no damage.
    - `flaws`: one of six VizWiz-style flaws (dark, bright, blur, framing, rotation, obscured), chosen with **uniform** weights.
    - `camera`: the calibrated camera simulation.
    - `mixed`: either flaws or camera.
  - **Real ImageNet-ES photos:** es-val, role `train`, manual settings, 800 scenes, 102,400 photos, never damaged.
  - **Batches:** each batch is 50% Tiny and 50% ES. Batch size 128, 5 epochs of 703 steps.
  - **Learning rate:** 1e-3 for the head, 2e-4 for the backbone.
  - **Checkpoint:** `best.pt` = the epoch with the best ES-tune auto accuracy, measured on a fixed 3,048-photo sample that covers all 200 tune scenes. All tests use `best.pt`.
- **Tiny only (old split):** the earlier runs, kept locally in `results/tiny_only_sample100/` (not in the repo). They were trained on Tiny-ImageNet only, using my old split and the old camera constants, and re-tested here on the full tests.

## Tests and their sizes

| Test | Photos | What it is |
|---|---:|---|
| Tiny held-out clean | 10,000 | Tiny role `tune` (50 per class), undamaged |
| Tiny held-out damaged | 10,000 | The same images with fixed `mixed` damage. This favours the `mixed` model, which trained on that kind of damage |
| ES-tune auto | 2,000 | 200 validation scenes, auto exposure. Used to pick the best epoch, so it is not a clean test |
| ES-test auto | 10,000 | 1,000 test scenes, auto exposure. Never seen in training or model selection |
| ES-test manual | 54,000 | The same 1,000 test scenes at 54 manual camera settings. Never seen |
| VizWiz-Classification | 2,397 | Photos taken by blind users that carry at least one of the 55 classes shared with Tiny. Predictions are limited to those 55 classes, and a prediction counts as right if it matches any of the photo's labels. Checked to have no overlap with any training file |

## Camera calibration

The camera constants were fitted to real ES manual photos at 64×64:
- **Fitting:** 3,840 photos from the train scenes.
- **Checking:** 2,560 photos from the tune scenes, which were never used for fitting.

On the tune scenes, the fitted constants are clearly closer to the real photos than the old defaults, so they were adopted (`configs/camera_model.json`, now `configs/baselines/camera_model.json`):

| Compared with real (tune scenes) | Brightness error | Noise error | Sharpness error | LPIPS ↓ | FID ↓ | Probe AUC (0.5 = can't tell) |
|---|---:|---:|---:|---:|---:|---:|
| Clean original | 0.297 | 0.86 | 1.27 | 0.392 | 141.1 | 0.996 |
| Old default constants | 0.166 | 0.84 | 1.39 | 0.372 | 100.0 | 0.995 |
| Fitted constants | **0.035** | **0.25** | **0.37** | **0.152** | **55.0** | **0.946** |

The full table and a picture are in [camera_calibration.md](camera_calibration.md) and [camera_calibration.png](camera_calibration.png).

- **The fit set grain and shake blur to 0.** The fitted values are shot noise 0, read noise 0 and shake 0, so camera mode now mainly changes brightness, through exposure from ISO, shutter and aperture plus a separate gain for each light level.
  - **Why no grain:** real ES photos look smooth even at high ISO, because of the camera's own noise reduction plus shrinking to 64 px.
  - **Why no shake:** the camera was on a fixed mount, so long shutter times don't blur.
- **What the simulation still misses:** colour (real photos are less saturated and bluish) and the dark monitor border. That is why the realism probe can still tell simulated from real (AUC 0.946).

## Findings

1. **Real ES photos in training matter most.**
   - On ES-test auto, the Tiny-only models score 10–18% and the Tiny + ES models about 51%.
   - The pretrained model, with no fine-tuning, scores 37.7%. This suggests fine-tuning on Tiny alone makes the model much worse on real camera photos than it was to begin with.
2. **The four augmentation modes are effectively tied on real photos.**
   - ES-test auto ranges from 50.3 to 51.6% and ES-test manual from 56.1 to 57.0%.
   - Most gaps are about one standard deviation between seeds or less.
   - `mixed` is slightly ahead on auto (51.6 ± 0.4 vs clean 50.7 ± 0.8), but that gap is within the seed spread.
   - `flaws` is lowest on every real test. The gap is small, about 1 point, but consistent.
   - Once real ES photos are in training, synthetic damage on Tiny adds little on the ES tests.
3. **Synthetic damage helps on synthetic damage.**
   - On Tiny held-out damaged, `mixed` (63.8) and `flaws` (62.0) beat `clean` (54.1) by 8–10 points, and `camera` is in between (57.7).
   - This test uses `mixed` damage, so it partly measures matching the training damage.
   - Augmentation costs 1–3 points on clean Tiny images.
4. **Fine-tuning hurts on VizWiz.**
   - Every fine-tuned model is 7–9 points below the pretrained model (about 41% vs 49.4%).
   - The Tiny + ES models are about 5–8 points above the old Tiny-only ones, but none of them get back to the pretrained level.
   - Likely reasons: VizWiz photos are full-size and the classes are broad, while fine-tuning on 64 px Tiny images and ES monitor photos narrows the model.
5. **Manual-setting photos gain less than auto ones.**
   - On ES-test manual, the Tiny + ES models are only about 3 points above pretrained-only (57.0 vs 53.7).
   - On ES-test auto they are about 13 points above (51 vs 37.7).
   - This is the case even though the ES training photos were all manual settings.
   - The number of epochs and the ES share per batch were not tuned. They may be worth a sweep.

## Notes and caveats

- **`VIZWIZ_COUNTS` was not used.** The constant in `augment.py` (framing 950, blur 672, rotation 273, …) was counted from the VizWiz **test** set; it matches the test's per-flag counts exactly. If it were used to weight the flaws, test information would leak into training. All runs use **uniform** flaw weights (`--flaw-weights uniform`), so it played no part.
- **Best-epoch selection:** ES-tune auto was used to pick the best epoch, so the ES-tune column is a little optimistic. ES-test and VizWiz were never used for any choice.
- **One seed per old model:** each old Tiny-only model has a single seed and was trained on a different split, so read those rows as a rough comparison.
- **Overnight interruption:** the Mac ran out of battery at 08:42 and slept until 12:00, during `camera` seed 0 (details in the local log `results/logs/overnight_notes.md`, not in the repo). The run resumed, and all 27 plan steps plus the 13 manual tests finished without failures. Only time was lost.
- **Logs:** each step's log is kept locally in `results/logs/` (not in the repo). `run_plan.log` lists the plan steps in order, and `run_manual_tests.log` lists the manual tests.
