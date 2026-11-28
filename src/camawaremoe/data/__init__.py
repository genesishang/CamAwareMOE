"""Datasets, corruptions and augmentations.

    datasets.py     get_dataset(cfg, split, transform): synthetic runs, VizWiz-Classification,
                    ImageNet-ES, each a list of Items (image file, labels in our 200 classes, meta)
    transforms.py   train/eval transforms from a model config (size, resize, normalisation)
    imagenet_es.py  ImageNet-ES es-val/es-test reader (real camera and lighting shifts)
    tiny_imagenet.py  Tiny ImageNet train/val reader (55 of its 200 classes are ours)
    camera_sim.py   camera simulator: a phone's exposure, blur, grain and JPEG for a scene
                    brightness, returning the photo and its settings (configs/sim/)

Planned:
    datasets        ImageNetSubset, TinyImageNet as a training source, mapped into the 200-class space the same way
    corruptions.py  blur, too dark/bright, rotation, framing crops, occlusion; each returns
                    the image plus its quality-issue label (router supervision)
    AugMix          in transforms.py (applied on the fly, not saved)
"""
