# data/: where every dataset and run lives

Nothing in here is in git except these READMEs; the folders show where things come from. The data
root is `$CAMAWAREMOE_DATA_ROOT`, or this folder when it isn't set. Every relative data path in the
configs (`output_dir`, `runs`, `images`, `root`) is relative to it. With a data root elsewhere,
copy this folder's READMEs there if you want the signposts too.

```
data/
  synthetic/       generated training images, one folder per generation run (FLUX or GAN)
  vizwiz/          VizWiz photos and annotations: the VizWiz-Classification test set, img2img sources
  imagenet_es/     ImageNet-ES: real camera and lighting shifts (es-val trainable, es-test test only)
  tiny_imagenet/   Tiny ImageNet: 64x64 photos, 55 of our classes (the GAN runs' clean inputs)
  imagenet_es_256/ optional 256 px copies of ImageNet-ES (only the Tiny ImageNet baselines use them)
  baselines/       the Tiny ImageNet baselines' splits (python -m baselines.index)
  runs/            training and evaluation runs, one folder per experiment and seed (baselines/: theirs)
  runs_quick/      --limit-batches quick checks; never real results
```

Each folder's README says what goes there, which command fills it, and which configs read it.
Rules: datasets are never overwritten (a new generation run gets a new folder), and nothing here
is edited by hand. See EXPERIMENT_CHOICES.md for why.
