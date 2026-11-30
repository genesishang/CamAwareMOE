# MobileNetV3 baselines

| Training data | Mode | Seeds | Tiny held-out clean % | Tiny held-out damaged % | ES-tune auto % | ES-test auto % (10,000) | VizWiz % (55 classes) | ES-test manual % (54,000) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| none (pretrained only) | - | - |  |  | 35.9 | 37.7 | 49.4 | 53.7 |
| tiny+es | clean | 0,1,2 | 77.4 ± 0.4 | 54.1 ± 0.5 | 50.1 ± 0.6 | 50.7 ± 0.8 | 42.4 ± 0.4 | 57.0 ± 0.5 |
| tiny+es | mixed | 0,1,2 | 76.1 ± 0.1 | 63.8 ± 0.3 | 46.4 ± 0.2 | 51.6 ± 0.4 | 41.7 ± 0.4 | 56.8 ± 0.4 |
| tiny+es | flaws | 0,1,2 | 74.7 ± 1.0 | 62.0 ± 1.3 | 49.0 ± 1.1 | 50.3 ± 0.7 | 40.4 ± 0.9 | 56.1 ± 0.3 |
| tiny+es | camera | 0,1,2 | 76.8 ± 0.0 | 57.7 ± 0.1 | 49.3 ± 1.1 | 51.2 ± 0.8 | 41.4 ± 0.5 | 57.0 ± 0.3 |
| tiny (old split) | clean | 0 | 78.6 | 47.0 | 8.1 | 10.2 | 34.3 |  |
| tiny (old split) | mixed | 0 | 77.2 | 64.0 | 14.9 | 15.2 | 34.6 |  |
| tiny (old split) | flaws | 0 | 76.9 | 62.8 | 15.6 | 17.4 | 34.3 |  |
| tiny (old split) | camera | 0 | 77.6 | 59.9 | 17.2 | 17.6 | 36.0 |  |

Test sizes: ES-test auto-exposure 10,000 photos (1,000 scenes, never trained on); VizWiz-Classification 2,397 photos with at least one of the 55 classes shared with Tiny-ImageNet (prediction restricted to those 55; right if it matches any label). ES-test manual settings 54,000 photos (same 1,000 test scenes, 54 camera settings each, never trained on). ES-tune: 200 validation scenes (2,000 auto photos), used to pick the best epoch. Tiny held-out: 10,000 images (50 per class), clean and with fixed damage.
Values are mean ± standard deviation over seeds when there are several. Tiny held-out and ES-tune use the best epoch (best ES-tune auto). "tiny (old split)" = the earlier Tiny-only runs (my own 450/50 split), re-tested on the full tests. Blank cells: not finished yet.
