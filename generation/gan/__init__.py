"""GAN-made training images: clean Tiny ImageNet photos turned into real-camera-looking ones.

Two generators, one config each in configs/generate/:

    gan_es.yaml           ImageNet-ES style, with known camera settings (pix2pix-style, paired data)
    cyclegan_vizwiz.yaml  VizWiz style, no settings (CycleGAN, unpaired data)

Steps, each `python -m generation.gan.<step> --config <config>` (scripts/gan_pipeline.sh runs them all):

    index         the image lists the other steps read (with test photos removed)
    check_pairs   gan_es only: do captures line up with their originals; which light is "on"
    train         train the generator
    evaluate      gan_es only: generated vs real photos of held-out scenes, setting by setting
    generate      images/<class>/ + metadata.jsonl, like a filtered FLUX run, so configs/data/ can use it
    realism       can a small classifier tell the generated images from real ones (AUC ~0.5 = realistic)
"""
