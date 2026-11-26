"""Model architectures.

Planned:
    backbone.py   shared ResNet-50 trunk (stem..layer3)
    experts.py    expert heads (layer4 + classifier), one per quality condition
    router.py     predicts expert weights (and quality issues) from trunk features
    moe.py        trunk + router + experts, combined logits

Rule: models/ never imports data/ (and vice versa); train/ and eval/ combine them.
"""
