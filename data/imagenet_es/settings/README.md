# ImageNet-ES camera settings

Verbatim copies of the settings grids from the ImageNet-ES repository
(https://github.com/Edw2n/ImageNet-ES/tree/main/settings), kept next to the downloaded images
and read by `camawaremoe.data.imagenet_es` (in git, unlike the rest of data/; for a data root
elsewhere, `scripts/download_imagenet_es.sh` copies them over). ImageNet-ES: Baek et al., "Unexplored Faces of Robustness and
Out-of-Distribution: Covariate Shifts in Environment and Sensor Domains", CVPR 2024; the dataset
is CC BY 4.0 (https://huggingface.co/datasets/edw2n/ImageNet-ES).

| File | Split | Settings | ISO | Shutter (s) | Aperture |
|---|---|---|---|---|---|
| `grid-options-4x4x4.csv` | es-val | 64 | 200, 800, 3200, 12800 | 0.4, 1/20, 1/160, 1/1250 | f/5.0, f/8.0, f/13, f/20 |
| `grid-options-3x3x3.csv` | es-test | 27 | 250, 2000, 16000 | 1/4, 1/60, 1/1000 | f/5.0, f/9.0, f/16 |

Row `idx` = k is folder `param_<k>` under `param_control/<light>/`. ISO changes fastest, then
shutter, then aperture. The shutter `0"4` is the camera's notation for 0.4 s. `auto_exposure`
shots have no settings here: the camera chose them and they weren't recorded.
