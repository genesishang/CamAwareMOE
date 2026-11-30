# data/synthetic/: generated training images

One folder per generation run, named by the generation config's `output_dir`. A run's folder is
created when it starts (Full run in the remote UI, or `python -m generation.generate`).

| Folder | Made by | Read by (configs/data/) |
|---|---|---|
| `schnell_i2i_v1/` | `configs/generate/schnell_i2i.yaml` (FLUX img2img from real VizWiz photos) | `synth_i2i_v1`, `synth_i2i_es` |
| `gan_es_v2/` | `configs/generate/gan_es_v2.yaml` (GAN 1: model/, index/ and checks; 12 epochs, a snapshot every 4 to pick the best epoch), with its two sets inside: `gan_es_v2_pc150_p0/` (manual settings) and `gan_es_v2_pc150_p1/` (auto-exposure) | `baselines.train`/`classifier --extra` |
| `cyclegan_vizwiz_v1/` | `configs/generate/cyclegan_vizwiz.yaml` (GAN 2, CycleGAN: model/ and index/), with its set inside: `cyclegan_vizwiz_v1_pc150_p2/` (VizWiz look) | `baselines.train`/`classifier --extra` |
| `diff_es/` | `configs/generate/diff_es.yaml` (the diffusion version of GAN 1: model/, index/ and checks), with its sets inside: `diff_es_pc150_p0/`, `diff_es_pc150_p1/` | `baselines.train`/`classifier --extra` |
| `diff_vizwiz/` | `configs/generate/diff_vizwiz.yaml` (the diffusion version of GAN 2: a VizWiz LoRA on Stable Diffusion 1.5, then img2img), with its set inside: `diff_vizwiz_pc150_p2/` | `baselines.train`/`classifier --extra` |
| `<run>/<run>_pc<N>_p<k>/` | any GAN or diffusion config with `--per-class N --part k`: part k of N clean images per class, made with that run's model, inside the run's folder; parts never share a source image. All four configs above make Genesis's way sets: all 200 Tiny classes, 150 per class, parts 0-2, the same photos across GAN and diffusion, with `index_train.csv` in the team format | `baselines.train`/`classifier --extra` |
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

GAN and diffusion runs (`generation.gan`) keep the model in the run folder and each set they make in a folder
inside it. A set uses the same `images/` and `metadata.jsonl`, so `kind: synthetic` reads it the same way, but has no
filter, no `rejected/` and no manifest. The run folder:

```
index/                   the image lists the GAN steps read (tiny, es_pairs or vizwiz_pool + vizwiz_excluded)
model/                   last.pt, sample grids, train_config.json, train_done.json (training finished),
                         eval_per_setting.csv, extra_checks.json, check_pairs.png, realism.json;
                         snapshots G_epochNN.pt with their own eval_per_setting_G_epochNN.csv and
                         extra_checks_G_epochNN.json
<run>_pc<N>_p<k>/        one set: images/<wnid>/, metadata.jsonl, index_train.csv (the team's format),
                         generation_config.json (the config and checkpoint its images came from),
                         realism.json, label_check.json, spot_check.png
```

Steps (FLUX): sources → manifest → generate → filter. Steps (GAN and diffusion, `scripts/gan_pipeline.sh`):
index → check_pairs → train → evaluate → extra_checks → generate → realism. A new prompt style or setting gets a new
config with a new `output_dir`, never a rerun into an existing folder (CONTRIBUTING.md).
