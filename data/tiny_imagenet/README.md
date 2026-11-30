# data/tiny_imagenet/: Tiny ImageNet

Filled by `scripts/download_tiny_imagenet.sh` (remote UI: Datasets → Tiny ImageNet). 248 MB.
200 ImageNet classes at 64×64; 55 of them are ours.

```
train/   500 photos per class
val/     50 per class, labels in val_annotations.txt
```

Read by `camawaremoe.data.tiny_imagenet`. Not trained on directly (EXPERIMENT_CHOICES.md 2.3), but
the diffusion runs (`generation.gan` steps, configs `diff_es` and `diff_vizwiz`) turn its train/ images
(all 200 classes, from the baselines index) into training images. val/ is never used by them: ImageNet-ES
re-shoots it.
