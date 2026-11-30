# data/imagenet_es/: ImageNet-ES, real camera and lighting shifts

Filled by `scripts/download_imagenet_es.sh` (remote UI: Datasets → ImageNet-ES). A 26 GB zip,
~54 GB of disk at peak. Tiny ImageNet photos shown on a screen and re-photographed with a real
camera under 2 lightings and many ISO / shutter / aperture settings. 55 of its classes are ours.

```
es-val/    param_control/, auto_exposure/, sampled_tin_no_resize/ (originals), .complete
es-test/   the same layout (originals in sampled_tin_no_resize2/), .complete
settings/  the camera settings behind each param_<k> folder (ISO, shutter, aperture), copied from
           the ImageNet-ES repo. In git, unlike the images; see settings/README.md
```

Used by:
- `configs/data/imagenet_es_test.yaml`: es-test, **test only**.
- `configs/data/es_val_train.yaml`: es-val as training data, split 90/10 by source photo. It
  leaves out every photo es-test also has, so es-test must be fully downloaded first (its
  `.complete` marker).
- `configs/generate/diff_es.yaml`: the camera diffusion model learns the camera from es-val (photo + original
  pairs), with the baselines index's tune scenes held out and the same es-test photos left out.
