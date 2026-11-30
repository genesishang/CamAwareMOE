"""Baselines on the Tiny ImageNet label space: plain classifiers (no experts, no camera settings).

Unlike the rest of the repo, which labels everything with the 200 VizWiz-Classification classes,
these models predict the 200 Tiny ImageNet classes (ImageNet-ES uses the same ones). VizWiz is then
scored on the 55 classes the two sets share. See README ("Baselines") and EXPERIMENT_CHOICES.md.

    python -m baselines.index          the fixed splits every baseline reads (run once)
    python -m baselines.train          MobileNetV3 on Tiny (+ real ES photos), hand-coded damage
    python -m baselines.test           ES-test / VizWiz (/ ES-test manual / ES-tune) for a checkpoint
    python -m baselines.collect        one table over every run
    python -m baselines.classifier     ResNet-50 / MobileNet on real data + synthetic sets
    python -m baselines.wise_ft        weight-average a fine-tuned model with the pretrained one
    python -m baselines.calibrate      fit the camera simulation to real ES photos
    python -m baselines.export         save the damaged Tiny images as a training set
    python -m baselines.preview        a picture of every flaw and a few camera settings

Everything reads and writes under the data root: the index in baselines/index/, runs in
runs/baselines/<run>/.
"""
