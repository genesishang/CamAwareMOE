# Camera simulation calibration (Check 01)

Fitted on 3840 ES train-scene manual photos (128 light x setting cells), checked on 2560 tune-scene manual photos (200 scenes, never used for fitting). Everything at 64x64, the size of our Tiny-ImageNet training images.

## Constants

| Constant | Old default | Fitted |
|---|---:|---:|
| ref_iso | 800 | 800 |
| ref_shutter | 0.00625 | 0.02102 |
| ref_aperture | 8 | 8 |
| exposure_power | 0.5 | 1.1 |
| shot_noise | 0.0015 | 0 |
| read_noise | 0.003 | 0 |
| shake_px_per_s | 0.6 | 0 |
| light gain l1 | 1 | 1 |
| light gain l5 | 1 | 0.308 |

## Fit sample (train scenes): per-setting error, lower is better

| Constants | Brightness error (0-1) | Noise error (log ratio) | Sharpness error (log ratio) | Loss |
|---|---:|---:|---:|---:|
| old default | 0.169 | 0.85 | 1.40 | 509.4 |
| fitted | 0.035 | 0.25 | 0.39 | 46.0 |

## Check on tune scenes (real tune photos vs each set), lower is better except AUC

| Compared with real | Brightness error | Noise error | Sharpness error | LPIPS | FID | Probe AUC (0.5 = can't tell) |
|---|---:|---:|---:|---:|---:|---:|
| (a) clean original | 0.297 | 0.86 | 1.27 | 0.392 | 141.1 | 0.996 |
| (b) old default | 0.166 | 0.84 | 1.39 | 0.372 | 100.0 | 0.995 |
| (c) fitted | 0.035 | 0.25 | 0.37 | 0.152 | 55.0 | 0.946 |

**Decision:** fitted constants adopted (configs/camera_model.json).

Errors are averaged over light x setting cells: brightness = |mean luminance difference| on a 0-1 scale; noise and sharpness = |log(simulated / real)| (0.10 is about 10% off). LPIPS compares each real photo with its own simulated version; FID compares the two sets.

Picture: [camera_calibration.png](camera_calibration.png) (original | real | old default | fitted).

![Camera calibration](camera_calibration.png)
