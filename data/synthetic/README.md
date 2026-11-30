# data/synthetic/: generated training images

One folder per generation run, named by the generation config's `output_dir`. A run's folder is
created when it starts (Full run in the remote UI, or `python -m generation.generate`).

| Folder | Made by | Read by (configs/data/) |
|---|---|---|
| `schnell_i2i_v1/` | `configs/generate/schnell_i2i.yaml` (FLUX img2img from real VizWiz photos) | `synth_i2i_v1`, `synth_i2i_es` |
| `gan_es_v1/` | `configs/generate/gan_es.yaml` (GAN: ImageNet-ES-style photos of Tiny ImageNet images, with their camera) | `synth_gan_es`, `synth_i2i_gan_es` |
| `gan_es_v2/` | `configs/generate/gan_es_v2.yaml` (the same GAN: 12 epochs, a snapshot every 4 to pick the best epoch) | none yet |
| `cyclegan_vizwiz_v1/` | `configs/generate/cyclegan_vizwiz.yaml` (CycleGAN: VizWiz-style photos of Tiny ImageNet images) | `synth_gan_vizwiz`, `synth_i2i_gan_vizwiz` |
| `cyclegan_vizwiz_v2/` | `configs/generate/cyclegan_vizwiz_v2.yaml` (the same CycleGAN with a weaker identity loss, 1 instead of 5) | none yet |
| `diff_es/` | `configs/generate/diff_es.yaml` (the diffusion version of GAN 1: the model, index and checks; its sets are parts) | the parts below |
| `diff_vizwiz/` | `configs/generate/diff_vizwiz.yaml` (the diffusion version of GAN 2: a VizWiz LoRA on Stable Diffusion 1.5, then img2img) | the part below |
| `diff_es_pc150_p0/`, `diff_es_pc150_p1/`, `diff_vizwiz_pc150_p2/` | the three diffusion sets on all 200 Tiny classes, Genesis's parts 0-2 (manual settings, auto-exposure, VizWiz look), with `index_train.csv` in the team format | `baselines.train`/`classifier --extra` |
| `<run>_pc<N>_p<k>/` | any GAN config with `--per-class N --part k`: part k of N clean images per class, made with that run's model; parts never share a source image | none yet; `baselines.train`/`classifier --extra` |
| `systematic_<mode>/` | `python -m baselines.export`: Tiny ImageNet images with the baselines' hand-coded damage (Tiny labels), `<wnid>/<image>_v<k>.jpg` + `index_train.csv` / `index_tune.csv` | `baselines.train`/`classifier --extra` only |

Inside a run folder:

```
images/<idx>_<class>/    kept images: the training set (after Filter → apply)
rejected/<idx>_<class>/  images the filter moved out (never deleted)
sources/                 FLUX runs: the prepared source photos (generation.sources)
manifest.jsonl           every planned image: class, prompt, seed, source photo, strength
metadata.jsonl           manifest + CLIP score and kept / reject reason (written by the filter;
                         training needs it)
counts.csv               per class: generated, kept, rejected, pass rate (what generation.topup reads)
manifest_topup.jsonl     images added by top-ups (generation.topup); topup_log.jsonl: one line per top-up
topup/                   only while a top-up runs: its working folder, deleted at the end
progress.json, generate.log, generation_config.json, ...
pilot/                   the pilot run (Sample run), same layout
```

GAN runs (`generation.gan`) use the same `images/` and `metadata.jsonl`, so `kind: synthetic` reads
them the same way, but have no filter, no `rejected/` and no manifest. Instead:

```
index/                   the image lists the GAN steps read (tiny, es_pairs or vizwiz_pool + vizwiz_excluded)
model/                   last.pt, sample grids, train_config.json, train_done.json (training finished),
                         eval_per_setting.csv, extra_checks.json, check_pairs.png, realism.json;
                         snapshots G_epochNN.pt with their own eval_per_setting_G_epochNN.csv and
                         extra_checks_G_epochNN.json
generation_config.json   the config and checkpoint the images came from
```

Steps (FLUX): sources → manifest → generate → filter. Steps (GAN, `scripts/gan_pipeline.sh`):
index → check_pairs → train → evaluate → extra_checks → generate → realism. A new prompt style or setting gets a new
config with a new `output_dir`, never a rerun into an existing folder (CONTRIBUTING.md).
