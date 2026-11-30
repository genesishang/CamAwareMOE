"""Diffusion versions of the two GANs, so GAN vs diffusion can be compared with everything else held fixed.

    diff_es      (camera.py)  the job of GAN 1: clean image + camera setting -> what that camera would have
                              captured. A small pixel-space U-Net trained from scratch on the same ImageNet-ES
                              pairs; the clean image is concatenated to the noisy input, the setting enters
                              the timestep embedding. DDIM sampling.
    diff_vizwiz  (vizwiz.py)  the job of GAN 2: a VizWiz look for Tiny ImageNet photos. A LoRA on Stable
                              Diffusion 1.5 learns the look from VizWiz photos (no labels needed); img2img on
                              each upscaled Tiny photo then applies it, and the Tiny label stays.

They run through generation.gan's steps (index, train, evaluate, extra_checks, plot_settings, generate,
realism) and scripts/gan_pipeline.sh like the GANs; generation.gan.common lists the modes. Extra steps:
python -m generation.diffusion.sweep (diff_vizwiz: pick the img2img strength by eye) and
python -m generation.label_check (any set: does a pretrained model still see the label?).
"""
