# data/baselines/: the splits the Tiny ImageNet baselines read

Written by `python -m baselines.index` (once, after downloading ImageNet-ES and Tiny ImageNet; re-running
gives the same files). Read by every `python -m baselines.<step>`.

```
index/
  imagenet_es.csv     every ImageNet-ES photo: split, capture (manual/auto), light, setting, wnid, label,
                      scene, clean original, role (train/tune/test), camera values for manual photos
  tiny_imagenet.csv   Tiny ImageNet train folder: wnid, label, role (450 train / 50 tune per class)
  classes.txt         the 200 Tiny ImageNet wnids in label order
  vizwiz_test.csv     VizWiz-Classification photos with a Tiny class (test only): labels, quality flags
```

Paths are relative to the data root. es-val photos of scenes es-test also has are left out. Runs go to
`runs/baselines/`. See README ("Baselines") and EXPERIMENT_CHOICES.md section 10.
