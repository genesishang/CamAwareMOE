"""Generated training images: clean Tiny ImageNet photos turned into real-camera-looking ones.

The steps the GAN pipeline had, now run by its diffusion versions (generation.diffusion), one config each in
configs/generate/. The GANs themselves are Genesis's (genesis-gan branch): this repo no longer trains its own.

    diff_es.yaml      ImageNet-ES style, with known camera settings (conditional diffusion, paired data)
    diff_vizwiz.yaml  VizWiz style, no settings (Stable Diffusion 1.5 LoRA + img2img)

Steps, each `python -m generation.gan.<step> --config <config>` (scripts/gan_pipeline.sh runs them all):

    index         the image lists the other steps read (with test photos removed)
    check_pairs   diff_es only: do captures line up with their originals; which light is "on"
    train         train the generator
    evaluate      diff_es only: generated vs real photos of held-out scenes, setting by setting
    generate      images/<class>/ + metadata.jsonl, like a filtered FLUX run, so configs/data/ can use it
    realism       can a small classifier tell the generated images from real ones (AUC ~0.5 = realistic)
"""
