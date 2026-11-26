"""Datasets, corruptions and augmentations.

Planned:
    datasets.py     SyntheticVizWiz, ImageNetSubset, TinyImageNet, VizWizIQ, VizWizEval,
                    all mapped into the 200-class space from camawaremoe.classes
    corruptions.py  blur, too dark/bright, rotation, framing crops, occlusion; each returns
                    the image plus its quality-issue label (router supervision)
    transforms.py   training/eval transforms, incl. AugMix (applied on the fly, not saved)
"""
