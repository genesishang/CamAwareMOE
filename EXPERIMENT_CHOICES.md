# Experiment choices

A log of the design decisions behind the CamAwareMOE experiments: what we chose, why, what we
rejected, and where it lives in the repo. The README and the configs say *how* things work; this
file says *why* they are the way they are.

**Adding a decision:** append a section under the right heading with a date, using the same fields
(Decision, Why, Rejected, Status, Where). Don't rewrite an old decision. If it changes, add a new
section that supersedes it and say which one it replaces.

Status values: **done** (in the code), **approved, in progress** (agreed, being implemented),
**planned** (agreed direction, not started), **open** (not decided yet).

---

## 1. Goal and comparison ladder

### 1.1 What we're trying to beat
- **Decision:** Build a mixture-of-experts (MoE) classifier that beats ResNet-50 on
  VizWiz-Classification (8,900 photos taken by blind people, 200 ImageNet classes, test only).
- **Why:** VizWiz photos are often blurred, dark, badly framed or obstructed. An ImageNet model
  trained on clean photos struggles with them, and experts that each specialise in one quality
  problem should help.
- **Status:** goal (2026-11-26).
- **Where:** README, `configs/data/vizwiz_cls.yaml`.

### 1.2 The ladder of experiments
- **Decision:** Each rung adds one thing, so every gain can be traced to its cause:
  1. **As-is baselines** (ImageNet weights, no training): `r50_asis`, `mobilenet_asis`.
  2. **Capacity check:** `r152_asis`. Does a bigger model alone close the gap?
  3. **Fair fine-tuned baseline:** `r50_ft_i2i`, ResNet-50 fine-tuned on the img2img synthetic data,
     3 seeds. The MoE must beat *this*, not just the as-is model, because it sees the same data.
     (`mobilenet_ft_i2i` is the small-model equivalent.)
  4. **Degraded fine-tune:** `r50_ft_i2i_degraded`, the same as rung 3 plus on-the-fly corruptions
     and camera simulation. It shows what the degradations alone add.
  5. **MoE** (future).
- **Why:** Without rungs 3 and 4, an MoE gain could just come from the synthetic data or the
  augmentation, not from the experts.
- **Status:** rungs 1–3 done (2026-11-27). Rung 4 done in code (2026-11-28) and not run yet. Rung 5 planned.
- **Where:** `configs/experiments/*.yaml`.

### 1.3 MoE shape
- **Decision:** A shared ResNet-50 trunk (stem to layer3), expert heads (layer4 + classifier), one
  per quality condition, and a router that predicts expert weights from the trunk's features.
- **Why:** Sharing the trunk keeps the cost close to one ResNet-50, which makes the comparison with
  the baseline fair.
- **Status:** planned. Not implemented.
- **Where:** `src/camawaremoe/models/__init__.py` (Planned section).
- **Superseded (2026-12-02) by 13:** 4 experts with a top-2 blend, built in `baselines/`.

### 1.4 Camera settings are predicted, never read
- **Decision:** At test time, the router gets camera settings (ISO, shutter, exposure) only as
  predictions from the pixels. Real settings (ImageNet-ES) and simulated ones (camera sim) are
  supervision during training only.
- **Why:** VizWiz images have no EXIF data (confirmed 2026-11-27), so test photos carry no metadata.
- **Status:** decided (2026-11-27).
- **Extended (2026-12-02) by 13.4:** settings may be read during training as the MoE router's input; every test
  score still uses none (f = 0). The one exception is a labelled upper-bound column, never a result.

---

## 2. Label space

### 2.1 The 200 VizWiz-Classification classes
- **Decision:** Every dataset is mapped into the 200 VizWiz-Classification classes, in VizWiz
  annotation order. A class's position is its training label.
- **Why:** That's what the test set is scored on. A single label space lets ImageNet-pretrained
  heads be reused, since each class has an ImageNet index.
- **Status:** done.
- **Where:** `src/camawaremoe/class_descriptions.json` (ImageNet index, WordNet id, plus
  hand-written `description`/`detail`/`settings`/`clip_label` for generation),
  `src/camawaremoe/classes.py`.

### 2.2 The new head starts from the ImageNet rows
- **Decision:** The 1000-class ImageNet output layer is replaced by a 200-class one that copies the
  ImageNet weights for our 200 classes (`head: imagenet_rows`).
- **Why:** Before any training, the model then predicts exactly what the ImageNet model predicts
  among our classes, so the as-is baselines are honest and fine-tuning starts from a sensible point.
- **Status:** done.
- **Where:** `src/camawaremoe/models/heads.py`.

### 2.3 Tiny ImageNet isn't a training source (yet)
- **Decision:** `r50_ft_i2i` trains on the img2img synthetic images only, not on Tiny ImageNet.
- **Why:** Only 55 of Tiny ImageNet's 200 classes are ours, and its images are 64×64, so it adds few
  class-labelled images. It may help later for learning camera conditions, where no class label is
  needed.
- **Status:** decided (2026-11-28). There is a Tiny ImageNet reader, but no dataset kind for training.
  Update (2026-11-29): the GAN runs (3.9) now use it as their clean input, so its 55 classes reach
  training through `synth_gan_es` / `synth_gan_vizwiz`, always as GAN output, never as the raw 64×64 photos.
- **Where:** `src/camawaremoe/data/tiny_imagenet.py`, `data/__init__.py` (Planned section).

### 2.4 The baselines keep the Tiny ImageNet label space
- **Decision:** `baselines/` (section 10) predicts the 200 Tiny ImageNet classes, not ours, and scores
  VizWiz on the 55 classes the two share.
- **Why:** it's how those runs were made and how their results table reads; switching would make every
  number in it stale. Their numbers are therefore **not comparable** with `results/summary.csv` (different
  classes, and a 2,397-photo VizWiz subset instead of all 8,900).
- **Where:** `baselines/classes.py`.

---

## 3. Synthetic data generation

Text-to-image (prompt v1/v2, `synthetic/schnell_v1` and `schnell_v2`, FLUX.1-dev) was dropped for img2img (3.3) on 2026-11-29, and its code and configs were removed.

### 3.1 FLUX.1-schnell, not FLUX.1-dev
- **Decision:** Generate with FLUX.1-schnell: 4 steps, 512×512, batched and compiled.
- **Why:** dev took ~30 s/image (~40 days for the dataset). schnell targets ~115k images in ~12 h on
  the RTX 5090.
- **Rejected:** FLUX.1-dev (quality, but too slow).
- **Status:** done (2026-11-26).
- **Where:** `configs/generate/schnell_i2i.yaml`, `generation/`.

### 3.2 Prompt versions are frozen
- **Decision:** A prompt version never changes once used; a new prompt style is a new version
  written to its own dataset folder. v3 (subject and setting only, for img2img) is the one in use,
  and a test pins its manifest.
- **Why:** Results must trace back to the exact prompts. Changing prompts creates a new dataset;
  it never silently changes an old one.
- **Status:** done (2026-11-27).
- **Where:** `generation/prompts.py`, `tests/test_prompts.py`.

### 3.3 img2img from real VizWiz photos
- **Decision:** Start each image from a real blind-user photo (from VizWiz-QualityIssues train/val),
  noised to strength 0.5, 0.65 or 0.8, and let the v3 prompt draw the class into it.
- **Why:** This keeps the real camera look and quality problems of VizWiz photos.
- **Status:** done (2026-11-27). Dataset `synthetic/schnell_i2i_v1`.
- **Where:** `configs/generate/schnell_i2i.yaml`, `generation/sources.py`.

### 3.4 No test photo ever becomes training data
- **Decision:** Remove from the source pool every VizWiz-Classification test image, by name, and
  any photo whose perceptual hash matches one (the same scene shot twice, or a re-saved copy).
- **Why:** Otherwise img2img could redraw a test photo into the training set.
- **Status:** done.
- **Where:** `generation/sources.py`.

### 3.5 CLIP filter
- **Decision:** CLIP ViT-L/14 zero-shot over all 200 classes. An image is kept if its true class is
  in the top 5. Near-duplicates are dropped and the best 500 per class are kept (575 generated per
  class). Rejected images are moved to `rejected/`, never deleted.
- **Why:** Some generations draw the wrong object. Filtering keeps the labels trustworthy and the
  classes balanced.
- **Status:** done.
- **Where:** `generation/filter.py`.

### 3.6 Clean images; damage is added in code
- **Decision:** Generated images are clean. Quality problems are added on the fly during training.
- **Why:** The labels for experts and the router are then exact, because we know what was applied.
  Diffusion models can't reliably draw a specified flaw.
- **Status:** done (2026-11-26). The degradation was added 2026-11-28 (see section 5).

### 3.7 Datasets are versioned folders
- **Decision:** A regenerated or re-filtered dataset gets a new folder (`synthetic/schnell_i2i_v2`) and
  never overwrites an old one.
- **Status:** done.
- **Where:** `configs/README.md`.

### 3.8 Splits are fixed by a hash
- **Decision:** Synthetic data is split 90/5/5 by a SHA-1 hash. img2img images are grouped by
  source photo, so a photo's images never land in two splits.
- **Why:** The split is reproducible without a stored file, and there's no leakage between
  train and val/test through a shared source photo.
- **Status:** done.
- **Where:** `src/camawaremoe/data/datasets.py` (`split_of`).

### 3.9 GAN-made camera photos (2026-11-29)
- **Decision:** Two GANs from the `genesis-gan` branch, brought into the generation pipeline as
  `generation/gan/` with one config each: `gan_es` (pix2pix-style, learns clean original → camera photo
  from ImageNet-ES es-val pairs, conditioned on ISO / shutter / aperture / light, or "auto") and
  `cyclegan_vizwiz` (learns the VizWiz look from unpaired images). Both turn Tiny ImageNet train images
  of our 55 classes into training images.
- **Why:** gan_es gives camera photos *with known settings* for any image, which real ImageNet-ES can't
  (only ~275 labelled source photos). The CycleGAN learns VizWiz's lighting, blur, noise and colour
  instead of hand-coding them (the camera sim does that). Its cycle loss keeps the object, so labels stay
  valid, but it can't learn framing problems, which change the layout the cycle loss protects.
- **How it fits the pipeline:**
  - Output is `images/<class>/` + `metadata.jsonl` (all `kept`, no filter), so `kind: synthetic` reads it.
    `source_id` is the Tiny ImageNet image, so its variants share a split (3.8). gan_es images carry their
    `camera`, read into the same `mode` / `light` / `iso` / `shutter` / `aperture` meta as ImageNet-ES.
  - Leakage rules match the rest: the GAN holds out exactly the es-val photos `es_val_train` holds out
    (same hash), drops es-val photos es-test also has, and removes VizWiz-Classification photos from the
    CycleGAN's VizWiz side by name and dHash (3.4). Only Tiny ImageNet *train* is used (ImageNet-ES
    re-shoots its val split).
  - Settings encoding reads the ImageNet-ES settings tables (`camawaremoe.data.imagenet_es`) instead of a
    second hard-coded copy of the grid.
  - Run folders, refusing to overwrite (a retrained model or changed settings need `--force` or a new
    `output_dir`), configs in `configs/generate/`, CPU tests in `tests/test_gan.py`.
- **Dropped from the branch:** `meta.with_dropout` (feeding settings to the classifier as an input with
  random dropout): unused by the GAN code, and it conflicts with 1.4 (camera settings are predicted, never
  read). The `--role tune` generation pass: realism is measured on the run's own images against held-out
  real photos instead. pandas: the few uses became plain Python, so no new dependency.
- **Open:** the GAN output covers 55 classes only, so alone it uses `loss_classes: covered` like
  `es_val_train`; the mixes with img2img don't need it.
- **Status:** built and tested on fake data (2026-11-29); not trained on the real data yet.
- **Where:** `generation/gan/`, `configs/generate/gan_es.yaml`, `configs/generate/cyclegan_vizwiz.yaml`,
  `configs/data/synth_*gan*.yaml`, `scripts/gan_pipeline.sh`, `scripts/slurm_gan.sh`.

### 3.10 GAN 1 v2: aligned inputs, snapshots, extra checks (2026-11-29)
- **Decision** (from genesis-gan's "gan1 fix" and "GAN 1 v2"):
  - **Aligned inputs.** The clean ImageNet-ES originals (`sampled_tin_no_resize`, not square and larger than
    64×64) were stretched to a square while the camera photos were centre-cropped, so a training pair didn't
    line up. Now the original is centre-cropped like its photo, shrunk to 64×64 and upscaled
    (`generation.gan.data.load_clean`). Generation sends Tiny ImageNet images through the same function, so
    the generator sees the same kind of input in training and generation.
  - **Snapshots.** `train.snapshot_every: N` saves a generator-only `G_epochNN.pt` every N epochs, to pick
    the best epoch instead of trusting the last one. `gan_es_v2.yaml`: 12 epochs, a snapshot every 4.
  - **Extra checks** (`extra_checks`) on any checkpoint: memorising (L1 on train vs held-out scenes),
    a "do nothing" baseline (the clean original against the real photo; the GAN must beat it), and per-camera
    ratios showing whether generated photos are smoother than real ones.
  - **Train first, generate later.** The branch commented out its generate steps to inspect the model
    first: `gan_pipeline.sh --train-only` (remote UI: GANs → Train and check) stops after the checks, and
    `generate --checkpoint G_epochNN.pt` makes the images from the chosen snapshot.
- **Caveat:** a `gan_es_v1` model trained before this change learned from stretched originals. Retrain it
  (GANs → Retrain) before using its images.
- **Status:** built and tested on fake data (2026-11-29); not run on the real data yet. No experiment reads
  `gan_es_v2` yet: add a data config for it once a snapshot is chosen.
- **Where:** `generation/gan/data.py`, `generation/gan/extra_checks.py`, `generation/gan/train.py`,
  `configs/generate/gan_es_v2.yaml`, `scripts/gan_pipeline.sh`.

### 3.11 Disjoint per-class parts, CycleGAN v2, settings plot (2026-11-29)
- **Decision** (from genesis-gan's "class-balanced disjoint generation" and "per-setting scatter plot"):
  - **Parts.** `--per-class N --part k` (or `generate.per_class` / `generate.part`) makes images from N clean
    Tiny ImageNet images per class only: slice k of a shuffle per class that doesn't depend on the config.
    Parts never share a source image, every class gets the same number, and part k is the same images for
    both GANs. So synthetic sets of equal size can be compared, or stacked, without two of them being
    variants of one photo. Each part goes to `<output_dir>_pc<N>_p<k>/`, made by the run's model (trained
    once), and keeps the full set in `<output_dir>/` untouched. Both values are in the settings guard.
  - **CycleGAN v2** (`cyclegan_vizwiz_v2.yaml`): identity loss weight 1 instead of 5, everything else the
    same. A weaker identity loss lets the generator change colour and lighting even where the input already
    looks plausible; the comparison isolates that one change.
  - **Settings plot** (`plot_settings`): GAN 1's main validity figure, real vs generated brightness, noise
    and sharpness per camera setting on held-out scenes. The pipeline draws it for `last.pt` and every
    snapshot, next to `evaluate`'s table.
- **Taken later:** the branch's plain classifier (`classify/train_classifier.py`, `run_cls.sh`) and WiSE-FT
  (`classify/wise_ft.py`) use the 200 Tiny ImageNet classes and the team index from `build_index.py`, so they
  came in with the mobilenet-baselines merge, which brings that index (section 10).
- **Status:** built and tested on fake data (2026-11-29); not run on the real data yet. No data config reads
  `cyclegan_vizwiz_v2` or a part yet.
- **Where:** `generation/gan/generate.py`, `generation/gan/common.py`, `generation/gan/realism.py`,
  `generation/gan/plot_settings.py`, `configs/generate/cyclegan_vizwiz_v2.yaml`, `scripts/gan_pipeline.sh`.

### 3.12 One version of each GAN: GAN 1 v2, GAN 2 v1 (2026-11-30)
- **Decision:** the team uses `gan_es_v2.yaml` for GAN 1 (12 epochs, a snapshot every 4, the best epoch picked by its
  checks) and `cyclegan_vizwiz.yaml` (v1, identity loss weight 5) for GAN 2. The other two configs, `gan_es.yaml`
  (GAN 1 v1: 30 epochs, no snapshots) and `cyclegan_vizwiz_v2.yaml` (identity loss weight 1), were removed, since
  they won't be used.
- **Consequences:** `synth_gan_es` (and so `synth_i2i_gan_es`, `r50_ft_i2i_gan_es`) now read `synthetic/gan_es_v2`;
  GAN 1 is the default config of the `generation.gan` steps, `gan_pipeline.sh` and `slurm_gan.sh`; the remote UI's
  GANs list has just these two (plus the diffusion versions). Run folders already made from the removed configs
  (`synthetic/gan_es_v1/`, `cyclegan_vizwiz_v2/`) are left alone; nothing reads them any more. An exception to the
  rule of keeping every config a run used (configs/README.md): git history still has them.
- **Where:** `configs/generate/`, `configs/data/synth_gan_es.yaml`, `generation/gan/common.py`, remote UI.

### 3.13 The GANs generate Genesis's way (2026-11-30)
- **Decision:** GAN 1 and GAN 2 now make their sets the way Genesis's do, the same as the diffusion versions
  (section 11.2): all 200 Tiny ImageNet classes (`classes: tiny`, Tiny labels, `index_train.csv`), 150 per class, 1
  variant, his part rule. GAN 1 makes part 0 with manual settings (`grid`) and part 1 with auto-exposure from its
  `sets:` list (`synthetic/gan_es_v2/gan_es_v2_pc150_p0/`, `_p1/`); GAN 2 makes part 2
  (`synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2/`).
  `source` is `gan_es` / `gan_vizwiz`, Genesis's names.
- **Why:** they made 55-class sets in our label space (3.9: `classes: ours`, GAN 1 with 2 variants and `settings: mix`),
  while the diffusion sets and Genesis's are 200-class Tiny-label sets. GAN vs diffusion has to compare equal sets: the
  same photos, sizes and labels, so only the generator differs.
- **How:** only `generate:` (and GAN 1's `sets:`) changed; `train:` and `data:` didn't, so the trained models are
  reused (`model_state` "done") and the pipeline goes straight to the checks and generation. A test checks that each
  GAN set has the same source photos as its diffusion twin. An exception to "never edit a config a run used": the
  change adds new sets in new folders and touches no existing output.
- **The old 55-class sets:** see 3.14 (deleted). The MoE experiments are to be rebuilt (plans changed: FLUX img2img
  isn't used for now); the rebuild will need a regular baseline, a diffusion-based and a GAN-based score, from these
  Genesis-way sets.
- **Remote UI:** the GANs menu is now **Generation**, one list: the two GANs first, then their diffusion twins.
- **Where:** `configs/generate/gan_es_v2.yaml`, `cyclegan_vizwiz.yaml`, `tests/test_gan.py`, `tests/test_diffusion.py`,
  `tools/remote-cli/src/actions.ts`.

### 3.14 Each set sits inside its model's folder; the old 55-class GAN sets are gone (2026-11-30)
- **Decision:** a GAN or diffusion set goes in a folder inside the folder of the model that made it, keeping its full
  name: `synthetic/diff_es/diff_es_pc150_p0/`, `synthetic/gan_es_v2/gan_es_v2_pc150_p1/`, and so on (before:
  sibling folders, `synthetic/diff_es_pc150_p0/`). Each set is still a set of its own (its own `metadata.jsonl`,
  `index_train.csv`, realism and label checks), so it can be copied alone, and the folder name stays unique.
- **Why:** the team asked for every image to sit with the model that made it.
- **Old 55-class GAN sets:** deleted on the 5090 (`gan_es_v2/images/`, `cyclegan_vizwiz_v1/images/` and their
  `metadata.jsonl`; their `model/` and `index/` stay). The configs that read them are removed: `synth_gan_es`,
  `synth_gan_vizwiz`, `synth_i2i_gan_es`, `synth_i2i_gan_vizwiz` and experiments `r50_ft_i2i_gan_es` / `_vizwiz`
  (group G in section 7). They had never been run; the MoE rebuild replaces them.
- **Moving existing sets:** a set made before this (e.g. a partly made `synthetic/diff_vizwiz_pc150_p2/`) is moved
  into its model's folder by hand (`mv`) before resuming; its `index_train.csv` is written at the end of
  generation, so a set still being made has no old paths in it. A finished set's `index_train.csv` would need
  regenerating (`generate`, which skips the images already there and rewrites it).
- **Remote UI:** Download → Synthetic set and Status list the sets inside model folders (`diff_es/diff_es_pc150_p0`).
- **Where:** `generation/gan/common.py` (`images_dir`), `tools/remote-cli/src/actions.ts` (`syntheticSetsCommand`).

### 3.15 Start all four, and re-runs skip finished checks (2026-11-30)
- **Decision:** the remote UI's Generation menu has **Start all four**: Run all steps for GAN 1, GAN 2 and both diffusion
  models at once, each in its own tmux session, after one confirmation (one already running is left alone). And
  `scripts/gan_pipeline.sh` skips a check whose result file is already in `model/` for that checkpoint
  (`eval_per_setting{tag}.csv`, `extra_checks{tag}.json`, `settings_scatter{tag}.png`, `check_pairs.png`,
  `strength_sweep.png`), as it already skipped training and images on disk.
- **Why:** so one click resumes everything without redoing work: the camera diffusion checks take ~20 minutes per
  checkpoint (4 checkpoints), and used to rerun on every start.
- **Safety:** training a new model deletes the old model's check results (`common.stale_results`; `check_pairs.png`
  stays, it checks the data), so an old result never passes for a new model. Realism and the label check still
  rerun (minutes).
- **Where:** `scripts/gan_pipeline.sh` (`check`), `generation/gan/train.py`, `generation/gan/common.py`,
  `tools/remote-cli/src/actions.ts` (`startAll`, `launchGan`).

### 3.16 The GAN sets are Genesis's images, not ours (2026-11-30)
- **Decision:** the GAN 1 and GAN 2 sets are Genesis's own images: `synth_es_manual` → `gan_es_v2_pc150_p0`,
  `synth_es_auto` → `gan_es_v2_pc150_p1`, `synth_vizwiz` → `cyclegan_vizwiz_v1_pc150_p2`, put in place by
  `python -m generation.gan.import_sets`. Our GANs' models and checks stay; their sets aren't generated.
- **Checks before replacing:** each of his sets must be exactly the photos our part rule picks (the same rule as his,
  3.13), with the same labels, the expected `source`, and (GAN 1) only manual or only auto cameras; otherwise
  nothing is replaced. 200 classes × 150, 128 px JPEGs, 1 variant.
- **Layout:** ours (`images/<wnid>/<stem>_v0.jpg`, `metadata.jsonl` with his camera settings as our camera rows),
  his `index_train.csv` rows and values kept (e.g. `capture: vizwiz_style`) with paths rewritten for the data
  root, and `imported.json` (where from, his CSV's sha256). A set of ours already there is kept as `<set>_ours/`.
- **Pipeline:** `generate` won't write into a set with `imported.json`, even with `--force` (it would otherwise
  rewrite `metadata.jsonl` / `index_train.csv` with our sampled cameras); realism and label_check run on his images.
- **Where:** `generation/gan/import_sets.py`, `generation/gan/generate.py`, `generation/gan/common.py` (`IMPORTED`).

### 3.17 The FLUX img2img experiments are removed (2026-12-01)
- **Decision:** the experiment configs that trained on the FLUX img2img images or on the old 55-class setup are
  deleted: experiments `r50_ft_i2i`, `mobilenet_ft_i2i`, `r50_ft_i2i_camsim`, `r50_ft_i2i_corrupt`,
  `r50_ft_i2i_degraded`, `r50_ft_es`, `r50_ft_i2i_es`, `r50_ft_i2i_camsim_es` (groups B, C, D in section 7), the
  data configs only they read (`synth_i2i_v1`, `synth_i2i_es`) and their recipes (`finetune_short`,
  `finetune_camsim`, `finetune_corrupt`, `finetune_degraded`). `run_all` now runs only the as-is baselines.
- **Why:** FLUX img2img isn't used for now, and the experiment table (section 12, run from `baselines/`) replaced
  this track; the MoE experiments are to be rebuilt on Tiny ImageNet's 200 classes. Left in place, **Run all**
  would still train them.
- **Kept:** the as-is experiments, `es_val_train` (the GAN and diffusion configs and both index builders read it),
  the test sets, `configs/sim/`, `configs/corrupt/` (the MoE rebuild can reuse them) and FLUX generation
  (`configs/generate/schnell_i2i.yaml`).
- **Results:** runs already made (e.g. `r50_ft_i2i`) keep their folders and stay in `results/summary.csv`, which is
  built from the runs' metrics files, not from the configs. The configs stay in git history, so every result is
  still traceable. Code sync never deletes, so the remote keeps its copies until removed by hand.
- **Where:** `configs/experiments/`, `configs/data/`, `configs/train/`, `src/camawaremoe/train/run_all.py` (`ORDER`).

### 3.18 The old camera simulator and corruptions are removed (2026-12-02)
- **Decision:** `src/camawaremoe/data/camera_sim.py`, `corruptions.py`, `configs/sim/`, `configs/corrupt/`, their
  tests, and the degrade path that used them (`Degrade` in `transforms.py`, the `camera_sim:` / `corruptions:` recipe
  keys, the `<data>_degraded_<pieces>` test copies in `train/loop.py`) are deleted.
- **Why:** nothing used them after 3.17: every experiment that named them was deleted without having been run, and
  the baselines and the MoE (built in `baselines/`) damage images with `baselines/augment.py`. 3.17 kept them for the
  MoE rebuild; that no longer applies.
- **Results:** none change. No finished run used them, and no synthetic set was made with them.
- **History:** sections 5.1-5.8 describe them as they were; the code is in git history (`e37e86b`, `fc34d66`).

---

## 4. Repo structure and configs

### 4.1 `generation/` lives outside `src/`
- **Decision:** Move `src/camawaremoe/generation` to a top-level `generation/` package. It imports
  the class list and utilities from `camawaremoe`, but nothing in the MoE code imports it.
- **Why:** It produces training data and isn't part of the MoE source.
- **Status:** done (2026-11-28). Commands are now `python -m generation.<step>`. Both remote sync
  lists include `generation/`. Run `uv sync` on the remote after pulling.
- **Where:** `generation/`, `pyproject.toml` (packages), `scripts/sync_to_remote.sh`,
  `tools/remote-cli/src/ssh.ts`.

### 4.2 Experiments stay in YAML
- **Decision:** Keep experiments as YAML pieces rather than Python dicts.
- **How it flows:**
  - `python -m camawaremoe.train --config configs/experiments/<name>.yaml` calls `load_experiment`
    (`utils/config.py`). That loads the named `model`, `data`, `train` and `eval` pieces from
    `configs/<folder>/<name>.yaml` and merges them into one `cfg` dict.
  - From there it's all `cfg[...]` lookups:
    - `build_model(cfg["model"])` (torchvision by name, then the 200-class head swap)
    - `build_transform`
    - `make_optimizer` / `make_scheduler`
    - `get_dataset`
    - `evaluate`
  - Each run saves the merged `cfg` as `config.yaml`.
- **Why:** Runs stay fixed and comparable, the remote GPU runs change a file name and not code, and
  teammates add experiments without touching the training loop.
- **Rejected:** Defining experiments in Python, in one `experiments.py` of plain dicts. It's easier
  to follow with go-to-definition, but it was considered and not chosen after walking through the
  YAML→code flow.
- **Status:** decided (2026-11-28).

### 4.3 Never edit a config after a run used it
- **Decision:** Copy it to a new name instead (e.g. `phone_v1` → `phone_v2`). A config that no run
  has used yet may still be edited.
- **Why:** Every result has to trace back to the settings that produced it.
- **Status:** project rule.
- **Where:** `configs/README.md`, `CONTRIBUTING.md`.

---

## 5. Degrading training images

### 5.1 Camera sim and corruptions split the quality problems
- **Decision:**
  - **Camera simulator** handles **DRK, BRT, BLR**: exposure, motion blur, ISO noise and JPEG.
  - **`corruptions.py`** handles only **FRM, OBS, ROT**: framing crop, finger occlusion, rotation.
  - Dark, bright and motion blur were removed from the corruptions plan.
- **Why:**
  - The camera sim renders exposure problems in a physically consistent way. A dark shot also
    gets grain and possible shake, as on a real phone. It also produces the camera-settings label
    `(log2 ISO, log2 shutter, ev)`.
  - Two generators for the same flaw would give different looks and conflicting labels, which
    would confuse the router.
  - The camera sim can't produce framing, rotation or obstruction, so corruptions cover those.
- **Rejected:** "Camera sim for camera parameters, corruptions for robustness" as the split. Both
  add robustness. The useful split is by which flaw each one can produce.
- **Status:** done (2026-11-28).
- **Where:** `src/camawaremoe/data/camera_sim.py`, `src/camawaremoe/data/corruptions.py`.

### 5.2 Corruptions: what and how often
- **Decision:**
  - framing (FRM): off-centre crop pushed against one side
  - occlusion (OBS): blurred, finger-like skin-tone shape from an edge
  - rotation (ROT): 90/180/270°, no small tilts
  - Each one is independent at p = 0.15, so about 60% of images get none.
- **Why:** These are the main VizWiz flaws the camera sim can't make. 15% is a first guess.
- **Status:** done (2026-11-28). Strengths are first guesses.
- **Where:** `configs/corrupt/vizwiz_v1.yaml`.

### 5.3 Framing keeps 30–60% of the photo
- **Decision:** Lowered from 50–80% to 30–60% of the area.
- **Why:** In a preview sheet, keeping 50–80% never cut the object off, so those images would have
  been labelled FRM wrongly.
- **Status:** done (2026-11-28).
- **Where:** `configs/corrupt/vizwiz_v1.yaml` (`framing.keep`).

### 5.4 Order of operations
- **Decision:**
  1. Corruptions on the full photo.
  2. Random crop and flip to 224.
  3. Camera sim at the size the model sees.
  4. Tensor and normalise.
- **Why:** Framing and occlusion act on the whole scene. Blur and grain must be at the scale the
  model meets.
- **Status:** done (2026-11-28).
- **Where:** `src/camawaremoe/data/transforms.py` (`Degrade`).

### 5.5 Quality labels are produced but not used yet
- **Decision:** Each degraded training image also returns its quality labels:
  - `camera`: `[log2 ISO, log2 shutter, ev]`, NaN without a camera sim
  - `flaws`: multi-hot over BLR, DRK, BRT, FRM, OBS, ROT

  The current loss uses only the class.
- **Why:** They're the supervision the MoE router and settings head will need. Producing them now
  means the data path won't change when the MoE arrives.
- **Status:** done (2026-11-28). No loss uses them yet.

### 5.6 When a camera shot counts as flawed
- **Decision:** Motion blur over 3 px (at 224 px across) → BLR. ev < −1 → DRK. ev > +1 → BRT.
  A clean shot gets no flags.
- **Why:** First-guess cut-offs. They're in the sim config, so they can be tuned without code changes.
- **Status:** done (2026-11-28). Added to `phone_v1` before any run used it.
- **Where:** `configs/sim/phone_v1.yaml` (`flaw_thresholds`), `CameraSim.flaws`.

### 5.7 Not included yet
- **Out-of-focus blur:** the camera sim makes only motion blur. Defocus would go in `corruptions.py`
  if wanted. Not included for now (2026-11-28).
- **AugMix:** still planned in `transforms.py`. It adds general robustness but no labels.

### 5.8 Overexposed shots (`phone_v2`)
- **Decision:** Add an "overexposed" case. In 10% of non-clean shots, the phone picks its ISO and
  shutter as usual, but the photo comes out 1.0–2.5 stops too bright, with blown highlights,
  and is labelled BRT. This goes in a new `configs/sim/phone_v2.yaml`. `finetune_degraded` switches
  to `phone_v2`, since that recipe has never been run.
- **Why:**
  - With `phone_v1`'s limits, auto-exposure can always expose even the brightest scene correctly.
    BRT then only comes from the small metering error, about 3 in 1,000 shots, against about 1 in
    10 for DRK. A future BRT expert would have almost nothing to learn from.
  - Real too-bright photos happen when the phone exposes for **darker surroundings while the object
    itself is brightly lit**: a label under a lamp, a screen, a sunlit patch.
  - (This was first described as "backlit". That's wrong: exposing for a bright background makes
    the subject *dark*.)
- **Rejected:**
  - Bigger metering error: it also adds random dark shots and blurs DRK and BRT.
  - Lower BRT cut-off (ev > 0.7): only slightly bright images, so a weak label.
  - Leave it: fine for a plain fine-tune, but it starves the router of BRT examples.
- **Status:** done (2026-11-28).
- **Where:** `configs/sim/phone_v2.yaml`, `camera_sim.py` (reads `overexposed` only when present,
  so `phone_v1` is unchanged), `configs/train/finetune_degraded.yaml`.
- **Measured** (20,000 sampled shots each): `phone_v1` BLR 22.6%, DRK 8.7%, BRT 0.3%;
  `phone_v2` BLR 22.4%, DRK 7.5%, BRT 7.8%.

### 5.9 Degraded validation, and a degraded test copy
- **Decision:**
  - **Validation:** in a degraded recipe, the validation set is degraded too. It uses the normal
    resize and centre crop, with the damage fixed per image by `(fixed seed, image path)`. It's
    identical every epoch, for every run seed and every experiment.
  - **Test:** the training data's synthetic test split is scored twice, clean
    (`metrics/<data>.json`) and degraded the same fixed way (`metrics/<data>_degraded_<pieces>.json`).
- **Why:** With clean validation, the kept epoch is the one best at *clean* photos, not bad ones.
  A clean-only test score can't show whether degrading helped. The fixed seed keeps epochs and
  runs comparable.
- **Rejected:** Leave it. VizWiz and ImageNet-ES would still show the effect, but the chosen epoch
  could be worse for bad photos.
- **Status:** done (2026-11-28).
- **Where:** `transforms.py` (`build_degraded_eval`, fixed seed `EVAL_SEED = 0`), `datasets.py`
  (passes each image's path), `train/loop.py` (`fit` and `evaluate_all`). Seeding by path and the
  per-recipe name were fixed after review: see 8.2.

### 5.10 Framed images aren't cropped twice
- **Decision:** An image that got the framing corruption skips the random crop's zoom. It's resized,
  centre-cropped to 224 and flipped. All other images keep the normal random crop (scale 0.35–1.0).
- **Why:** Framing keeps 30–60% of the photo and the random crop keeps 35–100% of that, so stacked
  they can leave only ~10% of the photo. The object may be gone entirely while the label still
  says it's there. The synthetic images are square, so the centre crop keeps the whole framed crop.
- **Rejected:**
  - Raise the random crop's minimum for every image: changes training for all images and hurts
    comparability with `r50_ft_i2i`.
  - Gentler framing: FRM labels become weak again (see 5.3).
  - Leave it: about 15% of images sometimes become meaningless examples.
- **Status:** done (2026-11-28).
- **Where:** `transforms.py` (`Degrade`).

---

## 6. Open items and known caveats (not decided)

- **`source_flaws` describe the source photo, not the generated image.** At strength 0.8, the
  generated image may no longer show its source's flaws. Treat these breakdowns with care.
- **img2img sources get a random class.** `generation/label_sources.py` guesses each source's real
  class, but nothing uses it yet.
- **The report is thin on spread:** a seed standard deviation for top-1 only, nothing for top-5 or
  the breakdowns.
- **ResNet-152** runs as-is only, so its optimizer settings are unused, and there's no `r152_ft_i2i`.
  That's needed if the MoE should be compared with a bigger model trained on the same data.
- **Reproducibility:** mixed precision, and cuDNN determinism isn't forced, so seeds may not
  reproduce bit for bit.
- **ImageNet-ES** has only 55 of our classes, but the model still predicts over all 200.
- **Sim and corruption strengths are first guesses.** The camera sim should be tuned against real
  ImageNet-ES photos, and the corruptions checked on real synthetic images, before results are trusted.
- **No results yet:** nothing has been run on this machine. There's no `results/summary.csv`.

---

## 7. The full experiment plan (2026-11-28)

- **Decision:** The experiments below, grouped by the question each answers. Every fine-tune uses
  3 seeds; everything is scored on VizWiz-Classification (the real judge), ImageNet-ES es-test and
  the training data's own test split.
- **Status:** A, B, C, D and G are built (configs in `configs/experiments/`); none has been run yet.
  E waits for C/D to pick the best data recipe; F waits for the MoE.
- **Update (2026-12-01):** B, C and D are removed (3.17), as G was (3.14); only A's configs remain. The experiment
  table (section 12) replaced this plan; the MoE experiments are to be rebuilt.

### A. Starting points: no training
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r50_asis` | ResNet-50 | none (ImageNet weights) | The baseline to beat. | exists |
| `r152_asis` | ResNet-152 | none | Does a bigger model alone close the gap? | exists |
| `mobilenet_asis` | MobileNetV3 | none | Phone-sized reference. Optional. | exists |

### B. Does our synthetic data help?: removed (3.17)
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r50_ft_i2i` | ResNet-50 | synthetic img2img, clean | The fair baseline: the MoE's data with no damage. | exists |
| `mobilenet_ft_i2i` | MobileNetV3 | synthetic img2img, clean | Optional. | exists |

### C. Which kind of damage helps?: removed (3.17)
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r50_ft_i2i_camsim` | ResNet-50 | synthetic + camera sim | The camera sim alone (dark, bright, blur, noise). | built, not run |
| `r50_ft_i2i_corrupt` | ResNet-50 | synthetic + corruptions | The corruptions alone (framing, finger, rotation). | built, not run |
| `r50_ft_i2i_degraded` | ResNet-50 | synthetic + both | Do the two add up? | built, not run |

### D. Real camera photos vs. simulated ones: removed (3.17)
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r50_ft_es` | ResNet-50 | ImageNet-ES es-val only, loss over its 55 classes | Real camera photos alone; a reference point, expected weak on VizWiz. | built, not run |
| `r50_ft_i2i_es` | ResNet-50 | synthetic + ImageNet-ES | Adding real camera photos. Needed to read the combined run. | built, not run |
| `r50_ft_i2i_camsim_es` | ResNet-50 | synthetic + camera sim + ImageNet-ES (not degraded) | Simulated and real together. | built, not run |

### G. GAN-made photos (3.9): removed (3.14)
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r50_ft_i2i_gan_es` | ResNet-50 | synthetic + GAN ImageNet-ES-style photos | Can generated camera photos stand in for real ones? Read against `r50_ft_i2i_es`. | removed (3.14) |
| `r50_ft_i2i_gan_vizwiz` | ResNet-50 | synthetic + GAN VizWiz-style photos | Does a learned VizWiz look help? Read against `r50_ft_i2i` and `r50_ft_i2i_camsim`. | removed (3.14) |

### E. A fair size comparison
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `r152_ft_<best>` | ResNet-152 | the best recipe from C/D | Is the MoE's gain from its design or its size? | after C/D |

### F. The MoE
| Experiment | Model | Trained on | Why it's needed | Status |
|---|---|---|---|---|
| `moe_<best>` | MoE | best recipe, with quality labels | The main result: must beat `r50_ft_<best>` and `r152_ft_<best>`. | MoE not built |
| `moe_<best>_nolabels` | MoE | best recipe, router learns on its own | Do the quality labels matter, or just having experts? | MoE not built |

### How the comparisons read
| Question | Compare |
|---|---|
| Does synthetic data help at all? | `r50_asis` → `r50_ft_i2i` |
| Does the camera sim help? | `r50_ft_i2i` → `r50_ft_i2i_camsim` |
| Do the corruptions help? | `r50_ft_i2i` → `r50_ft_i2i_corrupt` |
| Do real camera photos help? | `r50_ft_i2i` → `r50_ft_i2i_es` |
| Real or simulated, which is better? | `r50_ft_i2i_camsim` vs. `r50_ft_i2i_es` |
| Is the MoE better than a plain model? | `r50_ft_<best>`, `r152_ft_<best>` → `moe_<best>` |
| Do the quality labels matter? | `moe_<best>_nolabels` → `moe_<best>` |

### 7.1 Why these choices
- **`r50_ft_i2i_corrupt` was added** (not first asked for): without it the degraded run can't be split
  into camera-sim and corruption effects.
- **`r50_ft_i2i_es` was added** to make a 2×2 grid (camera sim yes/no × ImageNet-ES yes/no): without it,
  a gain in the combined run can't be credited to the camera sim or to the real photos.
- **Corruptions are left out of the D runs** so they measure camera effects only.
- **ImageNet-ES images never go through the camera sim:** they already carry real camera effects.
- **Train on es-val, never es-test:** es-test stays evaluation only. Its settings grid differs from
  es-val's, so it tests unseen settings, but it is the same kind of photo (a screen re-photographed),
  so ES-trained models will look better on it. VizWiz stays the judge.
- **`r50_ft_es` computes the loss over its 55 classes only.** With the normal loss, the 145 classes
  ImageNet-ES lacks are always wrong answers, so the model learns they never occur and fails on
  VizWiz. Leaving them out of the loss keeps their ImageNet head rows. It doesn't fully fix it (the
  backbone still drifts and the 55 may score higher overall), which is why `r50_ft_es` is a reference
  point, not a contender. The mixed runs don't need this: synthetic data covers all 200 classes.
- **These runs test the images, not the labels:** the current loss uses only the class. The camera and
  flaw labels only matter once the MoE (or a camera-prediction head) uses them; that is what F tests.
- **Rejected:** only the three runs first named (ImageNet-ES, camera sim, both): the combined run
  couldn't be read.

### 7.2 ImageNet-ES es-val is split 90/10, by source photo (2026-11-28)
- **Decision:** For training, es-val's labelled photos are split 90% train / 10% validation by source
  photo, so all 138 shots of a photo stay in one split. There is no separate test slice: es-test is
  the ImageNet-ES test. The validation slice is used only to pick the best epoch, never reported.
  Any es-val source photo that also appears in es-test is dropped from training (leakage guard).
- **Why:**
  - es-val has only ~275 labelled source photos (55 classes × 5). A 10% test slice (~27 photos)
    would be too noisy to read and would take photos away from training.
  - Every experiment keeps the epoch with the best validation score. That is early stopping on the
    right signal (unseen images) without cutting the learning-rate schedule short.
- **Rejected:**
  - **80/10/10 with an es-val test slice:** too few photos; es-test already tests ImageNet-ES.
  - **No validation, keep the last epoch** (train on 100% of es-val): simpler and uses ~10% more
    photos, but can't catch memorising, which is a real risk with ~275 photos, and it would break
    the "every experiment picks its best epoch" rule unless every experiment switched.
  - **Early stopping when training loss flattens:** training loss keeps falling while the model
    memorises, so it misses overfitting; and the flattening is mostly the cosine schedule shrinking
    the learning rate, so stopping would cut the schedule off at a still-high learning rate.
  - **Early stopping on validation with patience:** saves little time over 10 epochs and cuts the
    schedule short.
- **Status:** done (2026-11-28).
- **Where:** `configs/data/es_val_train.yaml`, `data/datasets.py` (`imagenet_es_items`), `train/loop.py`
  (an empty test slice is skipped, not scored).

### 7.3 How the D experiments are built (2026-11-28)
- **Mixing datasets:** a `kind: mix` data config stacks other data configs by name
  (`synth_i2i_es` = `synth_i2i_v1` + `es_val_train`), at their natural sizes. Each image keeps its
  `origin`, so results can be split by source. Re-weighting the parts is left for later if needed.
- **Real photos skip the damage:** ImageNet-ES images carry `real_camera`. A degrading recipe still
  crops and flips them, but adds no corruptions or camera sim, and their quality labels are NaN
  ("unknown", not "no flaws") so a future router loss can skip them instead of learning something false.
- **Covered-class loss:** `loss_classes: covered` keeps only the covered classes' scores in the loss
  (picked out, not set to −∞, so label smoothing stays finite), so the other head rows get no
  gradient. Validation and test still score all 200 classes. A mix ignores its parts' setting, since
  synthetic data covers every class.
- **Status:** done (2026-11-28).
- **Where:** `data/datasets.py`, `data/transforms.py` (`Degrade(damage=False)`), `train/loop.py`,
  `utils/config.py` (`load_data`), `configs/data/`, `configs/train/finetune_camsim.yaml`,
  `configs/train/finetune_corrupt.yaml`, `configs/experiments/`.

---

## 8. Fixes after the code review (2026-11-28)

Four reviewers read the changes (data and degradation, training and the batch runner, the remote UI
and docs, the tests). These are the decisions taken on what they found. All are done.

### 8.1 Runs can't silently mix settings or pass for finished
- **A changed config is refused, not resumed.** A run folder whose `config.yaml` differs from the
  experiment as configured now raises `ConfigChanged`, and the record of what ran is kept. More
  epochs, other `num_workers` and other test sets are allowed: they don't change what was trained.
  Anything else needs a new experiment name or `--force`. *Rejected:* overwriting `config.yaml` and
  resuming (the old behaviour): a run could resume with different damage while its record claimed
  the new recipe.
- **"Finished" means finished:** `done`, every configured epoch logged, and a metrics file for every
  dataset the run should score. A run finished before a new test set existed is scored on it
  without retraining. An empty test split gets a metrics file with n = 0 so it counts as scored.
- **Quick checks go elsewhere.** `--limit-batches` runs go to `<data root>/runs_quick/`, and
  `run_all` writes their report there, never to `runs/` or `results/summary.csv`. *Rejected:*
  never marking quick runs done: re-running a quick check would then retrain everything.
- **`run_all --force`** deletes the chosen experiments' runs and redoes them.
- **Where:** `train/loop.py` (`check_config`, `finished`), `train/run_all.py`, `train/__main__.py`.

### 8.2 Fixed damage follows the image, and each damage gets its own name
- **Seeded by the image's path** under the data root (`stable_hash`), not its position in the list.
  Adding images, re-filtering or reordering a mix no longer changes every image's damage, and
  validation and test images no longer share draws.
- **The degraded test copy is named after its damage pieces:** `<data>_degraded_<sim>_<corruptions>`,
  e.g. `synth_i2i_v1_degraded_phone_v2`. Recipes with different damage never share a report row.
- **Where:** `data/transforms.py` (`Degrade`), `data/datasets.py` (`item_key`), `train/loop.py`
  (`degraded_name`).

### 8.3 Label rules: only the labels change, not the training images
- **FRM from the area kept.** FRM = 1 when the framing corruption was applied *or* the random crop
  kept no more of the photo than framing does (60%). Before, ~38% of unframed crops kept less than
  that, off-centre, yet were labelled FRM = 0.
  *Rejected:* a milder random crop when corruptions are on: it would change the training images,
  so the degraded runs would no longer compare cleanly with `r50_ft_i2i`.
- **Source photo flaws are unknown, not absent.** When an img2img image's source photo had FRM, OBS
  or ROT by majority vote, that label is NaN: the generated image may keep the flaw. Blur, dark and
  bright stay with the camera sim, since img2img redraws those.
  *Rejected:* setting them to 1 (the generated image may not keep them, especially at strength 0.8).
- **Where:** `data/transforms.py` (`FRM_AREA`, `SOURCE_LAYOUT_FLAWS`).

### 8.4 Leakage and speed
- **es-val training needs es-test fully downloaded.** Its `.complete` marker must exist, and the
  photos to leave out are read from es-test's folder of originals. Before, a missing or half-extracted
  es-test meant nothing was left out, so test photos could end up in training.
- **The ImageNet-ES scan is cached** per process (it walks ~200k files).
- **Where:** `data/datasets.py` (`es_test_photos`, `_scan`).

### 8.5 The batch keeps going, and says why it stopped
- **One failing run no longer ends the batch.** The error is logged and the next run starts; the report
  is still written; the exit code says not everything finished.
- **Exit codes:** 0 all finished, 1 a run failed or didn't finish, 3 data missing (nothing trained).
- **Experiments whose runs are all finished skip the data check**, so removing old data doesn't block
  the batch.
- **Where:** `train/run_all.py`.

### 8.6 Remote UI
- **Running means the job is running**, not that its tmux window is open (windows stay open after a job
  ends so its outcome can be read). A finished batch or full run no longer blocks a new one or triggers
  the "GPU in use" warning; its window is closed when a new one starts.
- **GPU warnings go both ways:** Full run, Sample run and Filter warn about a running experiment batch,
  and Experiments warns about a running generation.
- **Run what's ready only starts on "data missing"** (exit 3), not on a crashed check.
- **The Experiments menu numbers never change meaning:** 1 Check, 2 Run all, 3 Run what's ready,
  4 Attach, 5 Stop, 6 Report only. *Rejected:* swapping choices by state: 3 meant Stop while running.
- **Sync removes code that moved** (`src/camawaremoe/generation/`), which rsync would leave behind.
- **Report only** finds the path even with spaces, tells "no results yet" from a failure, and its test
  no longer writes into the repo.
- **Where:** `tools/remote-cli/src/actions.ts`, `scripts/sync_to_remote.sh`.

### 8.7 Not changed
- **UI tests still wait fixed times** (~15 s of the run). The file's time limit was raised to 60 s;
  replacing the waits with polling is left for later.
- **Resume doesn't restore random-number state**, so a resumed seed isn't bit-identical to an
  uninterrupted one (a small effect on seed spread).

---

## 9. Topping up a run in place (2026-11-28)

- **Decision:** `python -m generation.topup` fills classes the CLIP filter left short, inside the same
  run: it reads `counts.csv`, generates `(target − kept) / pass_rate × 1.15` images per short class
  (new ids `<idx>_t<round>_<k>`, new seeds, the run's prompts and settings), keeps those that pass the
  same CLIP check as the filter (true class in the top 5; not a near-duplicate of the class's kept
  images, old or new) up to the target, adds them to `images/`, `metadata.jsonl` and
  `manifest_topup.jsonl`, rewrites `counts.csv`, logs the round in `topup_log.jsonl`, and deletes
  everything else, including the images that failed.
- **Why:** the first full img2img run kept only 57k of 115k images (49.7%); no class reached 500 and
  classes ranged from 143 to 470. A look at the rejected images showed the filter is right: most don't
  contain the object at all. So the fix is more images for the short classes, not a looser filter.
  Adding them to the same run keeps one dataset per generation config, with no mix configs.
- **This replaces 3.7 for top-ups only:** a top-up changes a dataset in place, so it is done **before
  any experiment trains on the run**. The team ensures that; the log records every round. A run's own
  `manifest.jsonl` is never changed, so Full run still resumes, and a later filter re-run includes
  the added images.
- **Rejected:**
  - A separate top-up dataset plus a mix config: traceable, but two folders and a mix for what is one
    dataset.
  - Keeping the failed top-up images in `rejected/`: they lack the object, so they are deleted.
  - Relaxing the filter (top-10/20): the rejected images really are wrong, so it would add label noise.
- **Status:** done (2026-11-28). The cause of the low pass rate is still open: img2img strength 0.5 may
  keep too much of the source photo for the object to appear; `metadata.jsonl` has each image's
  strength, and `--strengths 0.65 0.8` limits a top-up to the higher ones if so.
- **Where:** `generation/topup.py`, `generation/manifest.py` (`make_row`, shared with the manifest),
  `generation/filter.py` (reads `manifest_topup.jsonl`), `scripts/remote_topup.sh`, remote UI
  Filter → Top up.

---

## 10. Tiny ImageNet baselines (mobilenet-baselines merge, 2026-11-29)

### 10.1 One package, its own label space
- **Decision:** Sri's MobileNet baselines and Genesis's plain classifier and WiSE-FT live in `baselines/`, run
  as `python -m baselines.<step>`. They keep the 200 Tiny ImageNet classes (2.4) and read and write under the
  data root: the index in `<data root>/baselines/index/`, runs in `<data root>/runs/baselines/`. The
  calibrated camera model is `configs/baselines/camera_model.json`; the results write-up and tables are in
  `results/mobilenet_baselines/`.
- **Why:** they are a separate line of experiments (Tiny ImageNet + real ES photos, hand-coded damage) with
  finished results; folding them into `camawaremoe.train` would change their labels. Two trainers stay:
  `baselines.train` (MobileNetV3, the damage modes, mixed Tiny/ES batches, the results table) and
  `baselines.classifier` (ResNet-50 or MobileNet on real data plus synthetic sets, mixed precision, Slurm).
- **Where:** `baselines/`, `scripts/baselines_plan.sh` (the whole plan: was `run_plan.sh` and
  `run_manual_tests.sh`), `scripts/slurm_cls.sh` (was `run_cls.sh`).

### 10.2 The index is built in the repo, and es-test scenes are left out
- **Decision:** `python -m baselines.index` builds the splits the branch got from Genesis's
  `camera-moe/build_index.py` (run from a worktree): the same seed and the same draws, so the same 1 tune
  scene per class (es-val), 50 tune images per class (Tiny ImageNet train folder) and es-test as test. One
  change: **es-val photos of a scene es-test also has are dropped**, as `es_val_train` does (7.2), and the
  index refuses to build until es-test's list of originals is complete. It also writes `vizwiz_test.csv`
  (the VizWiz-Classification photos with a Tiny class), which both trainers and WiSE-FT read.
- **Why:** the team index kept those photos in training, so the branch's ES-test numbers may include a few
  scenes the model trained on. Camera settings come from the same tables as everywhere else
  (`camawaremoe.data.imagenet_es`), checked to equal the branch's grid formula.
- **Consequence:** `results/mobilenet_baselines/` was made with the old index and no longer matches the code
  exactly; it is kept as is, with a note, until the plan is re-run.

### 10.3 Synthetic runs as extra training data
- **Decision:** `--extra` (both trainers) takes CSVs in the index format, as before, or a synthetic run folder
  (FLUX or GAN, e.g. `synthetic/gan_es_v2/gan_es_v2_pc150_p0`). A run's labels are mapped to Tiny classes by WordNet id;
  images of classes Tiny doesn't have, rejected images, and images made from a **held-out (tune) Tiny image**
  are left out. `--extra-n` is split evenly over the sets, class-balanced. Runs with extras are named after
  their sets and get their own rows in the table.
- **Why:** the GANs make their images from Tiny ImageNet train images, including the 50 per class the
  baselines hold out; without the filter those would leak into the held-out check.
- **Caveat:** the GANs hold out es-val scenes by `es_val_train`'s hash, not by this index, so GAN 1 may have
  trained on ES-tune scenes. That only touches best-epoch selection, never ES-test or VizWiz.

### 10.4 Smaller changes
- The old Tiny-only split (`--split old`), the folder-scanning test mode and the 100-photo ES sample are gone:
  they only reproduced rows the results already mark as not comparable.
- The camera calibration's realism probe is `generation.gan.realism` (now a function, `probe`), so it no
  longer needs Genesis's worktree; its AUCs may differ slightly from the committed table.
- The 256 px ImageNet-ES copies (`scripts/download_imagenet_es_256.py`) go to `<data root>/imagenet_es_256/` in
  the layout of `imagenet_es/`; `python -m baselines.index --es-root imagenet_es_256` indexes them. The
  committed results were made from these copies.
- `VIZWIZ_COUNTS` in `baselines/augment.py` was counted on the VizWiz test photos; every run uses uniform flaw
  weights, so it is never used.
- **Status:** built and tested on fake data (2026-11-29); the index and runs haven't been rebuilt on the real
  data yet.

---

## 11. Diffusion versions of the GANs (2026-11-29)

From Genesis's design note "Diffusion versions of our GAN pipelines" (Joyce's question: GAN vs diffusion).

### 11.1 Only the generator changes
- **Decision:** each GAN gets a diffusion twin that does the same job and goes through the same steps, checks and
  pipeline: the same training data, input photos, labels, set sizes, checks and classifier runs.
  - `diff_es` (twin of GAN 1): a pixel-space U-Net (~74M parameters, 128 px) trained from scratch on GAN 1's
    ImageNet-ES pairs, preprocessing (64 px, then enlarged), 4x auto-exposure weighting and 6-number condition.
    The clean image is concatenated to the noisy input (SR3 / Palette); the condition goes through a small MLP into
    the timestep embedding, not text (text handles exact numbers like ISO 3200 vs 12800 poorly). EMA weights,
    DDIM sampling (50 steps).
  - `diff_vizwiz` (twin of GAN 2): a LoRA (rank 16) on Stable Diffusion 1.5, trained on the same VizWiz pool as
    the CycleGAN with one caption ("a vizwiz-style photo"), then img2img on each upscaled Tiny photo with "a
    vizwiz-style photo of a {class}", shrunk to 128 px so resolution isn't the difference.
- **Why:** with everything else fixed, a difference in classifier accuracy can only come from the generator.
- **Rejected:** FLUX or Stable Diffusion for the camera model (slow, built for 512-1024 px, weak at exact numeric
  conditioning; FLUX also needs bf16, which Turing's Quadro RTX 8000 lacks); latent diffusion for it (the 8x VAE
  smooths away the sensor noise the per-setting checks measure); VizWiz photos as img2img inputs (they mostly show
  objects outside our classes and have no labels, so the outputs have no reliable label).

### 11.2 The comparison is against Genesis's GAN sets
- **Decision:** the diffusion sets match Genesis's existing GAN sets (`synth_es_manual`, `synth_es_auto`,
  `synth_vizwiz`): all 200 Tiny ImageNet classes, 150 train photos per class, his part rule (shuffle the index's
  Tiny train rows with `random_state=0`, rows k*150..(k+1)*150-1 of each class), parts 0 / 1 / 2 for manual /
  auto / VizWiz, 128 px JPEG at quality 95, and his `index_train.csv` columns. A test checks the rule against his
  code line by line.
- **How:** `generate.classes: tiny` reads the Tiny train photos from the baselines index (never its 50 held-out per
  class), labels with Tiny ids and keeps the wnid; `--settings grid / auto` (or a config's `sets:` list) makes the
  manual and auto sets from one model. Main's own GANs can make the same kind of set with the same keys.
- **Since 3.13** main's GANs make sets in this format too; Genesis's own sets are still compared as they are.

### 11.3 The camera models train on the index's scenes
- **Decision:** `data.es_split: index` takes the ImageNet-ES train / tune scenes from the baselines index (800 / 200,
  1 tune scene per class), the scenes Genesis's GAN 1 and the baselines' ES-tune use. `diff_es`, `gan_es` and
  `gan_es_v2` use it; `es_split: hash` (the default without the key) keeps the old `es_val_train` split.
- **Consequence:** main's `gan_es` runs trained before this used the hash split. Their `train_config.json` no
  longer matches the config, so the pipeline stops and says so (`model_state` "changed") until they're retrained
  with `--force`, instead of checking or using a model trained on other scenes.

### 11.4 The same checks for every set
- **Decision:** GAN 1's checks run on `diff_es` unchanged (`load_generator` returns a sampler called like the GAN:
  `G(clean, condition)`): per-setting brightness / noise / sharpness and FID, extra checks, the settings plot, on
  last.pt and every snapshot. `realism` runs on every set. New for every Tiny-class set, Genesis's included:
  `generation.label_check` (does an ImageNet ResNet-50's top-5 still contain the label, for the set and for the
  clean photos it was made from) and a 50-image spot-check grid. `diff_vizwiz` also draws a strength sweep (0.3 /
  0.45 / 0.6 on 20 photos) to pick `generate.strength` by eye before the full run.
- **Status:** built and tested on fake data with tiny random models (2026-11-29). Not trained on the real data
  yet. The strength in `diff_vizwiz.yaml` (0.45) is a placeholder until the sweep is looked at.
- **Where:** `generation/diffusion/` (`camera.py`, `vizwiz.py`, `sweep.py`), `generation/label_check.py`,
  `generation/gan/generate.py` (`classes: tiny`, the part rule, `index_train.csv`), `generation/gan/index.py`
  (`es_split`), `configs/generate/diff_es.yaml`, `diff_vizwiz.yaml`, `scripts/gan_pipeline.sh` (`--settings`,
  `sets:`, sweep, label check).


## 12. The experiment table (2026-11-30)

The plan from here on. Every trained row has 3 seeds (0, 1, 2); row 1 has none to vary. "Real" is Tiny ImageNet
train (90k, 450 per class, with our damage) + the ImageNet-ES training scenes (800 scenes, manual settings and
auto exposure, never damaged), 50% of each batch from each. "Our damage" is `--mode mixed`. The GAN set is
Genesis's three 30k parts (3.16), the diffusion set our three (11); each part is 150 per class of the same Tiny
photos as its twin. `scripts/baselines_plan.sh` runs every row but the MoE ones; run folders are
`exp<row>_<model>_s<seed>`.

**The rows are in `configs/baselines/experiments.yaml`** (12.7): each experiment's question, its runs, what they train
on (by dataset name), the damage, and what to compare with; `python -m baselines.table` prints them with every
synthetic set traced to its generator and what that was trained on. The MoE rows are in it since 2026-12-02 (13.6):

| # | Model | Trained on | Question |
|---|---|---|---|
| 2d / 3d / 4d | MoE | the same as 2a / 3a / 4a | MoE scores 1-3: against the a / b / c models trained on the same data |
| 5d | MoE | the same as 5 | Row 5's control for the MoE (added 2026-12-02) |
| 14d / 15d / 16d | MoE | the same as 14 / 15 / 16 (clean) | Does the MoE help without our damage? |
| 20d | MoE | the same as 20 (clean + the 90k `systematic_mixed` copies) | Does the MoE gain from damage made once? (added 2026-12-02, 12.10) |
| 8 | MoE, fixed equal gates | data of the best of 2d / 3d / 4d | Does the router matter? |
| 9a / 9b / 9c | MoE without settings / with settings dropout / + hand flaw labels | the same | What do the settings and hand labels add? |

### 12.1 The MoE trains next to the baselines on the same data
- **Decision:** the MoE runs are 2d, 3d and 4d, in the baselines' rows, not rows of their own: each MoE score
  compares with the a / b / c models trained on exactly the same data. Rows 8 and 9 use the best of the three.
- **Status:** coming soon. The MoE isn't built; the remote UI has **Experiments → MoE benchmarks** as a
  placeholder, and the plan leaves those rows out.
- **Update (2026-12-02):** built and in the plan (section 13). Row 9 became 9a-c, and 14d-16d were added.

### 12.2 The ES training photos are manual and auto
- **Decision:** `baselines.train` now trains on the ES training scenes' auto-exposure photos too (`--es-captures
  all`, the default; ~8,000 more, ~110k in all). `--es-captures manual` is the old behaviour.
- **Why:** the headline ES test is auto exposure, and the table says manual + auto.
- **Run names:** a run's folder name is how the plan knows it's done (its `summary.json`), and the old name
  (`<model>_tiny+es_<mode>_s<seed>`) doesn't say which ES photos were used. Without a change, a run with auto photos
  would land in the old manual-only folder: the plan would skip it as finished, and the table would mix the two.
  So runs with auto photos are `<model>_tiny+es-all_<mode>_s<seed>` (table rows: `exp<row>_...`), `config.json`
  records `es_captures`, and the table's training data says "tiny+es (manual)" or "(manual + auto)". The
  MobileNet runs in `results/mobilenet_baselines/` are manual only and stay as they are.

### 12.3 AugMix
- **Decision:** `--mode augmix` (row 11: AugMix in place of our damage) and `augmix+mixed` (row 12: our damage,
  then AugMix). torchvision's `AugMix` at its defaults (severity 3, 3 chains, alpha 1), on every image.
- **Not included:** the paper's Jensen-Shannon consistency loss: every row keeps the same loss, so only the
  augmentation differs.

### 12.4 Row 1 for every model, row 5's control
- `baselines.test --pretrained-only --model resnet50|resnet152|mobilenet_v3` (folders `pretrained_only_resnet50/`,
  `pretrained_only_resnet152/`; MobileNet stays in `pretrained_only/`).
- Row 5's 90k hand-damaged copies are `baselines.export --modes mixed --roles train`
  (`synthetic/systematic_mixed/`), the same damage as training, made once by the plan before the runs.
- **Where:** `baselines/train.py`, `data.py` (`MODES`, `AUGMIX`), `test.py`, `collect.py`,
  `scripts/baselines_plan.sh`, `tools/remote-cli/src/actions.ts`, `tests/test_baselines.py`.

### 12.5 Progress board
- **Decision:** `python -m baselines.progress` draws the table's progress: a bar per run (done with its ES-test auto
  score, running with its epoch and time left, queued, waiting for its sets, failed) and the ETA for everything left.
  `scripts/remote_baselines.sh` opens it (`--watch`, every 20 s) in a pane above the plan in the `baselines` tmux
  window; Tiny ImageNet baselines → **Progress** in the remote UI prints it once.
- **ETA:** a running training from its own speed (blended with the typical time over its first 10%); everything
  else from the average time that kind of step (train / test / manual) took for that model in this plan, or a rough
  guess per model until one has (marked `~` / `?`). Divided by how many models run at once; rows waiting for sets
  aren't counted.
- **One list of rows:** `configs/baselines/experiment_table.txt` (since 12.7 `experiments.yaml`) holds the rows and
  their sets; the plan and the board both read it. Every step writes `logs/status/<step>` (running / ok / fail with times), and the plan writes
  `logs/plan_state` (its pid, runs at a time, steps, optional rows, GPU rules). A run counts as done from its result files, so
  runs from before the board count too; a step marked running whose plan has stopped counts as queued.
- **Where:** `baselines/progress.py`, `configs/baselines/experiments.yaml`, `scripts/baselines_plan.sh`,
  `scripts/remote_baselines.sh`, `tools/remote-cli/src/actions.ts`.

### 12.6 Runs share the GPU by model size (2026-12-01)
- **Decision:** the plan runs up to `JOBS` runs at once (default 4; the remote UI's **Packed by model** sets 2-4 by
  CPU cores), within the `gpu:` rules in `configs/baselines/experiments.yaml` (12.7): at most 1 ResNet-152, 2 ResNet-50s and
  4 MobileNets at once, and ResNet-152 apart from ResNet-50 (never at the same time). MobileNets run next to anything.
- **Why:** two ResNet-152s, or a ResNet-152 next to a ResNet-50, risk running out of GPU memory on the 5090, while
  MobileNets are small. A fixed `JOBS=N` either wasted the GPU on MobileNets or risked the big models.
- **Order:** still seed 0 of every row, then 1, then 2; within a seed, model by model in the order of the limit lines
  (ResNet-152s, then ResNet-50s, then MobileNets), so the big models rarely wait on each other. Each pass starts
  every queued run that fits. A run that has to wait holds back later runs of its model and of the models kept apart
  from it, so a ResNet-152 waiting for ResNet-50s to finish isn't skipped forever.
- **Out of GPU memory anyway:** a step whose log shows a CUDA out-of-memory error goes back to the front of the queue
  and runs again with nothing else running; a second one counts as a failure. A run holds its slot from training to
  its last test.
- **Board:** the ETA allows for the limits and the apart pair, and the header shows what's running by model.
- **Where:** `scripts/baselines_plan.sh` (`fits`, `reap`, `has_work`, the queue), `configs/baselines/experiments.yaml`,
  `baselines/progress.py` (`read_rules`, `eta_seconds`), `tools/remote-cli/src/actions.ts` (`packedBaselineJobs`),
  `tests/test_baselines.py`.

### 12.7 The table is a YAML file that says what each row trains on (2026-12-01)
- **Decision:** `configs/baselines/experiments.yaml` replaces `experiment_table.txt`. It names, each once with a
  description and its path: the real datasets (`sources`: `tiny_train`, `es_train_scenes`, `vizwiz_pool`), the
  generators (`generators`: what each is, its config, who made it, and `trained_on` as a description plus the sources),
  the synthetic sets (`data`: one per 30k part, with its generator, its input photos, settings, size and folder) and
  the damage kinds. Each experiment then gives its question, `trains_on` as a list of those names, `damage` /
  `extra_damage` as lists of damage kinds, `compare_with`, and its runs (a model name, or a run that overrides
  `trains_on` / `damage`, as row 10 does).
- **Why:** the text table was written for the parsers (`row 3a resnet50 mixed GAN_P0,GAN_P1,GAN_P2 none`): it didn't
  say which GAN, what it was trained on, or which question a row answers, and the questions lived only in this file.
- **Checks:** `baselines/table.py` is its one reader. Loading fails on a name that isn't defined, a trained run without
  both `tiny_train` and `es_train_scenes` (`baselines.train` always loads both), or a damage list the trainer doesn't
  have (`[ours]` -> `mixed`, `[augmix]`, `[ours, augmix]` -> `augmix+mixed`; extra `[]` / `[geometric]`). The runs,
  set paths and GPU rules it gives were checked to be exactly the old table's (29 runs).
- **Readers:** `python -m baselines.table` prints the overview; `--plan` prints the flat lines
  `scripts/baselines_plan.sh` reads (the set marked `made_by_plan`, the hand-damaged copies, is the one the plan
  exports itself); `baselines.progress` imports `read_table` / `read_rules` from it.
- **Unconfirmed:** GAN 2's `trained_on` describes our copy's config; what Genesis's own run trained on is to be
  confirmed (`unconfirmed: true`, shown in the overview). The `compare_with` lists of rows 3, 6, 7, 10, 12 and 13 were
  filled in from the questions; the old table named only row 11's and 3 vs 4.
- **Where:** `configs/baselines/experiments.yaml`, `baselines/table.py`, `baselines/progress.py`,
  `scripts/baselines_plan.sh`, `tests/test_baselines.py`, `README.md`.

### 12.8 Clean-mode rows 14-20, one seed, ResNet-152 last (2026-12-02; seeds changed in 12.9)
- **Decision:** seven new experiments, all with **no damage on the Tiny photos** (`--mode clean`, `damage: []` in the
  table), tiny+es (manual + auto) as always, **seed 0 only**, each for ResNet-50 / ResNet-152 / MobileNetV3 (a / b / c):

  | # | Trains on, beyond tiny+es | Damage on the extra images | Compare with |
  |---|---|---|---|
  | 14 | nothing | - | 2 (the same with our damage) |
  | 15 | the GAN set (all 3 parts, 90k) | none | 3, 14 |
  | 16 | the diffusion set (all 3 parts, 90k) | none | 4, 14, 15 |
  | 17 (optional) | the GAN set | geometric (framing / rotation / obscured) | 6, 15 |
  | 18 (optional) | the diffusion set | geometric | 7, 16, 17 |
  | 19 | the same 90k Tiny photos again (`tiny_clean_copy`: the Tiny index's train rows) | none | 14 |
  | 20 | row 5's 90k copies with our damage made once (`tiny_hand_damaged`) | none | 2, 5, 14 |

- **Why:** rows 2-7 all damage Tiny on the fly (`--mode mixed`); 14-18 are the same data without it, so each pair shows
  what our damage adds. "Systematic corruptions" (20) is the damage as a fixed, pre-made set next to clean Tiny instead
  of on the fly. 17 and 18 use the same geometric damage as 6 / 7, so GAN vs diffusion stays a fair pair.
- **Row 19 is a sanity check:** extra images join the Tiny side of each batch and an epoch stays one pass of Tiny alone
  (`baselines/train.py`), so in clean mode a second copy of the same photos gives the same pool in the same proportions
  for the same number of steps. It should score like 14; a gap would point at a bug or seed noise. Kept on purpose.
- **Order:** the table now has `seeds` (default `[0, 1, 2]`) and `wave` (default 1) per experiment. The plan runs wave 1
  (rows 2-13, every seed) before wave 2 (rows 14-20), and `gpu: last: [resnet152]` puts every ResNet-152 run, the old
  rows' too, after all the others: required ResNet-50 / MobileNet runs, optional ones, required ResNet-152s, then
  optional ResNet-152s. It is queue order, not a barrier: a ResNet-152 starts once no ResNet-50 is left to start and a
  slot is free, so it can run next to the last MobileNets. Most of the 20 ResNet-152 runs (2b-7b x 3 seeds, plus 14b,
  15b, 16b, 19b, 20b; with `OPTIONAL=1` also 13b x 3, 17b, 18b) then run one at a time; the board's ETA counts them
  after the others.
- **Status:** done in code (2026-12-02), not run yet.
- **Where:** `configs/baselines/experiments.yaml`, `baselines/table.py` (`seeds`, `wave`, `read_last`, `[] -> clean`),
  `scripts/baselines_plan.sh` (`add_runs`, `SEEDS_<row>`, `WAVE_<row>`, `LAST`), `baselines/progress.py` (each row's own
  seeds, `eta_seconds(..., last)`), `tools/remote-cli/src/actions.ts`, `README.md`, `tests/test_baselines.py`.

### 12.9 Clean-mode rows 14-20 get seeds 1 and 2 (2026-12-02)
- **Decision:** the 21 baseline runs of rows 14-20 (a / b / c: ResNet-50 / ResNet-152 / MobileNetV3, optional 17 and 18
  included) now have seeds 0, 1 and 2, like rows 2-13. Seed 0 of each is already done; the plan skips finished runs, so
  only seeds 1 and 2 are new (42 runs; 30 without `OPTIONAL=1`, of which 10 are ResNet-152). The MoE's clean runs
  (14d / 15d / 16d) stay at seed 0.
- **How:** a run in the table may now set its own `seeds`, which win over its experiment's. Rows 14-20 say
  `seeds: [0, 1, 2]`, and 14d / 15d / 16d say `{model: moe, seeds: [0]}`. Still wave 2, and every ResNet-152 run still
  goes last.
- **Why:** with one seed, the clean rows can't be compared with rows 2-7 (mean ± std over 3 seeds), and gaps such as
  14 against 19 (which should match) can't be told apart from seed noise.
- **Where:** `configs/baselines/experiments.yaml`, `baselines/table.py` (a run's `seeds`), `scripts/baselines_plan.sh`
  (comments), `tests/test_baselines.py`.

### 12.10 Row 20 gets an MoE run, 20d (2026-12-02)
- **Decision:** a new run 20d: the MoE (13, default settings) on row 20's data: tiny+es (manual + auto), clean
  (`--mode clean`), plus the 90k hand-damaged copies saved once (`tiny_hand_damaged`,
  `synthetic/systematic_mixed/index_train.csv`). Seed 0 only, like 14d-16d (`{model: moe, seeds: [0]}`), wave 2.
- **Why:** against 14d (clean, no copies) it shows what damage made once adds to the MoE, and against 20a-c it is the
  MoE's score on that data, the same way 14d-16d sit next to 14-16.
- **Not in the presentation set:** it runs after it, with the other clean MoE runs (13.10).
- **Where:** `configs/baselines/experiments.yaml`, `scripts/baselines_plan.sh` (comments), `README.md`,
  `tools/remote-cli/src/actions.ts`, `tests/test_baselines.py`.

### 12.11 A second VizWiz score over all 200 classes (2026-12-07)
- **Decision:** a new test, `vizwiz_200`: the same 2,397 VizWiz photos as `vizwiz`, but the model may pick any of the
  200 Tiny-ImageNet classes; a guess is right if it matches any of the photo's labels. The 55-class `vizwiz` score
  stays as it was (still the plan's default test); the new one is an extra column, "VizWiz % (200 classes)".
- **Why:** the 55-class score tells the model which classes VizWiz can contain, which no deployed model knows. The
  200-class score drops that hint; the gap between the two shows how much the restriction helped. Photos with no
  Tiny class stay out of both, since no guess could ever be right on them.
- **How:** `baselines.test --tests vizwiz_200 --tag vizwiz200` -> `test_summary_vizwiz200.json`, so
  `test_summary.json` is untouched. It needs a new pass over the photos (the saved predictions were already limited
  to the 55), no retraining. `scripts/vizwiz_200.sh` runs it for every finished run and rebuilds the table.
- **Where:** `baselines/test.py` (`VIZWIZ`), `baselines/collect.py`, `scripts/vizwiz_200.sh`, `README.md`,
  `tests/test_baselines.py`.

---

## 13. MoE architecture and decisions (2026-12-02)

The camera-aware mixture of experts, as agreed on 2026-12-01 and 2026-12-02. It supersedes 1.3 (shape and where
it lives) and extends 1.4 (settings may be read during training). Code: `baselines/moe.py`.

### 13.1 Where it lives: in `baselines/`, next to the baselines
- **Decision:** the MoE is built in `baselines/` (Tiny ImageNet's 200 classes, VizWiz scored on the 55 shared), with
  the baselines' trainer, data, splits, epochs, schedule and best-epoch rule (ES-tune auto). It runs in the experiment
  table's rows (12.1), not in `src/camawaremoe/models/` as 1.3 planned.
- **Why:** each MoE score must compare with the a / b / c models trained on exactly the same data, in the same label
  space. The `camawaremoe` package predicts the 200 VizWiz classes, so its numbers wouldn't line up.
- **Supersedes:** 1.3's "Where" (`src/camawaremoe/models/`).

### 13.2 Shape: shared trunk, 4 experts, top-2 blend
- **Decision:**
  - **Trunk:** ResNet-50 stem to layer3, ImageNet weights, shared.
  - **Experts:** 4, each a copy of ResNet-50's layer4 plus a new 2048 → 200 layer.
  - **Router:** [pooled layer3 features (1024) ; settings embedding (64)] → MLP (256) → softmax over the 4 experts.
  - **Blend:** keep the top 2, rescale their weights to sum to 1. Final logits = w1 · logits1 + w2 · logits2. Each
    image runs only its 2 experts.
  - **Size:** 70.3M parameters; per image the trunk plus 2 of the 4 layer4s run, about 4.9 GFLOPs (ResNet-50 4.1,
    ResNet-152 11.5). The b runs (ResNet-152, 60M) stay the size check.
- **Why 4, not one per flaw (7):** 7 full layer4s would be about 113M parameters, far beyond ResNet-152, and the
  "close to one ResNet-50" argument of 1.3 would fail.
- **Rejected:** a weighted sum over all experts at test (dense compute); combining probabilities instead of logits;
  hard top-1 at test (training and test use the same top-2 rule).

### 13.3 The experts start apart: a small random nudge
- **Decision:** every expert's layer4 starts from ImageNet's, plus seeded Gaussian noise scaled to each weight
  tensor's own spread (σ = 0.01, `--moe-nudge`). BatchNorm statistics are left alone.
- **Why:** identical starting experts give the router no reason to tell them apart, so they can stay copies.
- **Rejected:** noisy gating (noise on the router's scores during training).

### 13.4 Camera settings: a gated embedding with a learned "missing" vector
- **Decision:** e = f · MLP(s) + (1 − f) · m.
  - s = (log2 ISO, log2 shutter in s, log2 f-number), standardised with ImageNet-ES's own settings grid (fixed numbers).
  - f = 1 when the photo's settings are known and used, else 0.
  - m is a trainable vector.
  - NaN settings are zeroed before the MLP, so nothing leaks when f = 0.
- **Photos with settings:** ImageNet-ES manual photos; Tiny photos that got the camera sim; the synthetic ES-style parts
  (p0, `mode: param_control` in their `metadata.jsonl`, now read by `extra_table`). Auto-exposure photos, the
  VizWiz-look parts and everything else: f = 0.
- **Test time (1.4 still holds):** every reported score is f = 0 (`model(x)`): VizWiz has no EXIF, so the router never
  sees settings at test.
- **Upper bound:** for MoEs whose router reads settings, ES-test manual is also scored with f = 1 and the real settings
  (`test_summary_manual_settings.json`, the collect table's "ES-test manual, with settings (upper bound, MoE)" column).
  It is labelled as the teacher pass, an upper bound, never a result, and never used to pick an epoch or data.
- **The 2026-11-29 note in 3.9** ("Dropped from the branch: `meta.with_dropout` ... conflicts with 1.4") was a record of
  a branch feature left out of the GAN merge, not a ruling on the MoE. Settings as a router input are brought in here on
  purpose, for training only. That note is left as it is.

### 13.5 Training: teacher and student passes with KL
- **Decision:** the default MoE (`--moe-settings kl`):
  - **Student (f = 0):** every image; CE (label smoothing 0.1, like the baselines).
  - **Teacher (f = 1):** only photos with settings; CE as well.
  - **KL:** KL(teacher ‖ student) on the class outputs + λ · KL on the gates (λ = 1, `--moe-kl-gate-weight`), the
    teacher detached. The gate KL is measured on the full 4-way softmax, before the top-2 cut (zeros after the cut
    would make it unstable).
  - **Load balancing:** Switch Transformer style, weight 0.01 (`--moe-balance-weight`).
  - **No flaw labels:** the experts learn on their own.
  - **Learning rates:** trunk and the experts' layer4 2e-4; new parts (expert heads, router, settings MLP, m) 1e-3.
  - The teacher reuses the trunk's features, so its extra cost is the router and 2 experts on that subset.
- **Why two passes:** the f = 0 path, the one every test uses, trains on 100% of the photos with settings, and learns
  to route like the teacher that sees them.
- **Rejected:** 50% settings dropout as the default: the f = 0 path would see only half of them, with nothing telling
  it what the settings would have changed. It stays as ablation 9b.
- **Logged per epoch** (`history.json`): the loss terms, each expert's share of the top-2 slots, and for each group of
  training images (each flaw, ES manual / auto, synthetic) how often each expert was the top choice. That shows whether
  the experts specialised without using any flaw label.

### 13.6 The rows
| Row | MoE | Trains on | Seeds | Question |
|---|---|---|---|---|
| 2d / 3d / 4d | default | the same as 2a / 3a / 4a | 3 | MoE scores 1-3: against the a / b / c models on the same data |
| 5d | default | the same as 5: tiny (damaged on the fly) + ES + the 90k saved hand-damaged copies | 3 | Row 5's control for the MoE: do 3d / 4d beat 90k more damaged images? (added 2026-12-02) |
| 14d / 15d / 16d | default | the same as 14 / 15 / 16 (clean mode) | 0 (wave 2; the run's own seeds, 12.9) | Does the MoE help without our damage? |
| 20d | default | the same as 20: clean tiny + ES + the 90k saved hand-damaged copies | 3 (wave 2; was 0, then 0-1, 13.13) | Against 14d: what does damage made once add to the MoE? (added 2026-12-02, 12.10) |
| 8 | fixed gates: all 4 experts at 1/4, no router, no settings | best of 2d / 3d / 4d | 3 (wave 3) | Does the router matter, or is it averaging 4 heads? |
| 9a | no settings: f = 0 always, one pass, no KL | the same | 3 (wave 3) | Do camera settings help the router? |
| 9b | 50% settings dropout, one pass, no KL | the same | 3 (wave 3) | Does the two-pass KL beat the simple trick? |
| 9c | default + hand flaw labels | the same | 3 (wave 3) | Do hand labels for the router help? |

- **9c's hand labels:** a router CE (weight 0.1, `--moe-flaw-weight`) to a fixed expert per named flaw: clean → e0,
  dark / bright → e1 (light), blur → e2, framing / rotation / obscured → e3 (geometry). Only images with a named flaw of
  ours: Tiny's damage, and the geometric flaws added to synthetic images. ES photos, camera-sim shots and plain synthetic
  images get no label (their settings reach the router through e).
- **Why 9c adds labels instead of removing them:** the default MoE learns its experts on its own (decided 2026-12-01),
  so the hand-labelled run is the separate experiment. It also keeps the default meaning the same in the clean rows
  14d-16d, where Tiny has no flaws to label.
- **Earlier row 9** ("MoE without quality labels", 12) is replaced by 9a-c.
- **Soft vs hard routing:** 9c's labels and row blv's flaw teacher are soft routing (a loss pulls the router; the
  router still picks the experts). Row hard (19) is the hard version. The routing types of every MoE run: 19.1.

### 13.7 Picking the data for rows 8 and 9
- **Decision:** once every seed of 2d, 3d and 4d is done, `python -m baselines.pick_best` reads each run's full
  ES-tune auto score (`summary.json`, with best.pt) and picks the row with the best mean over its seeds. A tie goes to
  the row named first. Rows 8 and 9a-c then train on that row's data. The plan runs it itself (wave 3).
- **Why ES-tune auto:** it's the validation set every run already uses to pick its epoch. The test sets are never
  looked at.
- **Traceability:**
  - `runs/baselines/moe_pick.json`: every seed's score, the means, the pick, the reason, the data and when.
  - `runs/baselines/moe_pick.md`: the same as a dated entry for the pick log (13.8). The remote UI's **Tiny ImageNet
    baselines → Results** copies both files back to the Mac with the results table and shows the entry.
  - Each run of rows 8 / 9 has `data_from` in its `config.json`.
  - A pick that changes (e.g. a re-run changes a score) keeps the old one under `previous` and warns that runs
    trained on it need redoing.
  - The progress board shows the pick and its reason.
- **Until then:** rows 8 / 9 wait and are listed at the end of the plan ("Waiting for the pick of their data").

### 13.8 Pick log
The pick for rows 8 / 9a-c, from `moe_pick.md` (copied to the Mac by **Baselines → Results**) once
`baselines.pick_best` has made it:

- *Not picked yet: 2d / 3d / 4d haven't run.*

### 13.9 Defaults and where they live
- **Defaults:** nudge σ 0.01; settings embedding 64; router hidden 256; λ (gate KL) 1; KL temperature 1; load balancing
  0.01; flaw-label weight 0.1 (9c); two MoEs on the GPU at a time, never next to a ResNet-152 (`gpu:` in the table;
  one at a time until 13.10).
- **Status:** done in code (2026-12-02), tested on fake data, not run yet.
- **Where:**
  - `baselines/moe.py` (model, `moe_loss`, routing statistics), `baselines/models.py` (`build_model("moe")`).
  - `baselines/train.py` (`--model moe`, `--moe-*`, `--data-from`), `baselines/data.py` (`camera_columns`; settings of
    the synthetic sets into `info`), `baselines/evaluate.py` (`with_settings`), `baselines/test.py`
    (`es_test_manual_settings`), `baselines/collect.py` (MoE variants, the upper-bound column).
  - `baselines/pick_best.py`, `baselines/table.py` (`moe:` options, `data_from`), `configs/baselines/experiments.yaml`.
  - `scripts/baselines_plan.sh` (MoE options, wave 3 and the pick, the `upper_` step), `baselines/progress.py`.
  - `tools/remote-cli/src/actions.ts` (Experiments → MoE benchmarks; Baselines → Results copies the pick back),
    `tests/test_baselines.py`.

### 13.10 Run order: the presentation set first (2026-12-02)
- **Decision:** with the baselines done, only the MoE runs are left (24, then 27 with 5d). The table's `first:` list names the
  runs the presentation needs (11, then 14 with 5d). The plan runs them before everything else, in this order:
  1. **2d / 3d / 4d / 5d, seed by seed:** seed 0 of all four (a full comparison as early as possible), then seed 1,
     then seed 2. These complete the headline and make the pick (13.7) possible.
  2. **8 and 9a, seed 0,** once the pick is made.
  3. **Their ES-test manual tests** (and upper bounds, 2d / 3d / 4d / 5d only).
  4. **Everything else** (below).
- **Why these 11:** the presentation's claim is "a camera-aware MoE beats the same-size baselines trained on the same
  data, and its camera-aware parts are why".
  - 2d / 3d / 4d are the MoE scores 1-3 against the a / b / c baselines on real, GAN and diffusion data.
  - 8 (fixed gates) answers "is it just an ensemble of 4 heads?".
  - 9a (no settings) shows the settings router + KL helps: without it "camera-aware" is only a name.
  - 5d (added 2026-12-02) is row 5's control for the MoE: tiny + ES + the 90k hand-damaged copies saved once
    (`tiny_hand_damaged`), so 3d / 4d's gain can be told apart from "90k more damaged images". It is not one of the
    pick's candidates (the pick stays the best of 2d / 3d / 4d).
  - The upper bound on 2d / 3d / 4d / 5d shows how much more real settings would give.
  - One seed is enough for a presentation's ablations.
- **Later, after the presentation** (they run in the same plan, after the 11):
  - seeds 1 and 2 of 8 and 9a: spread over seeds for the write-up
  - 9b (settings dropout, no KL): a method detail, KL against a simpler trick
  - 9c (+ hand flaw labels): a follow-up question
  - 14d / 15d / 16d (clean mode): a side question, whether the MoE helps without our damage
  - 20d (clean + the 90k saved hand-damaged copies, seed 0; added 2026-12-02, 12.10): what damage made once adds
  - ES-test manual for 8 / 9a seed 0: the ablations are judged on ES-test auto and VizWiz
- **How:**
  - **Pick kept by the full rule:** 8 and 9a still wait for the 3-seed pick. Picking on seed 0 alone was rejected:
    a pick that changed later would mean redoing the ablation runs and undercut the slide.
  - **The MoE slots are held** while 8 s0 / 9a s0 wait for the pick, so a later run can't take them. Deferred manual
    tests may still use an idle slot meanwhile.
  - **Manual tests deferred:** a presentation run trains and runs its test (ES-test auto, VizWiz); its ES-test manual
    tests (54,000 photos each) and upper bound come after all 14.
  - **Two MoEs at a time** (`moe: 2`), since nothing else needs the GPU now. A run that still runs out of memory is
    retried alone.
- **Board:** presentation rows are marked `*`; the header gives their own count and ETA.
- **Status:** done in code (2026-12-02), not run yet.
- **Where:** `configs/baselines/experiments.yaml` (`first:`, `gpu: limits`), `baselines/table.py` (`read_first`),
  `scripts/baselines_plan.sh` (`FIRST`, the queue's `part`, `pick_held`, `training_ahead`), `baselines/progress.py`,
  `tests/test_baselines.py`.

### 13.11 Tuning: expert nudge x load-balancing weight (2026-12-08)
- **Decision:** a full 3 x 3 grid over the two MoE settings most likely to decide whether the experts specialise:
  - **nudge** (13.3), the noise added to each expert's starting layer4, as a share of each weight tensor's spread:
    **0.01** (default), **0.05**, **0.1**. Stopped at 0.1: more starts to undo the ImageNet weights.
  - **load-balancing weight** (13.9): **0.001** (weaker: experts can specialise), **0.01** (default), **0.05**
    (stronger: all 4 experts get used).
- **Setup:** the default MoE (settings router + KL, no flaw labels) on row 20's data: clean mode, Tiny + ES + the 90k
  hand-damaged copies with **v1** of our flaws (`tiny_hand_damaged`; v1 is the set we have now), seed 0. Row 23.
- **The grid** (the default corner is 20d seed 0, already in the plan, so it isn't trained twice):

  | nudge \ balance | 0.001 | 0.01 | 0.05 |
  |---|---|---|---|
  | 0.01 | tune1 | 20d | tune2 |
  | 0.05 | tune3 | tune4 | tune5 |
  | 0.1  | tune6 | tune7 | tune8 |

  Runs are `tune1`-`tune8` (row 23), not 23a-h: the plan's `ONLY=` picks steps by substring, so `23d` would also run
  under `ONLY=3d`. `ONLY=tune` runs just the grid.

- **Pick:** by ES-tune auto, the same validation score as 13.7; never ES-test or VizWiz, so the tuning does not leak into
  the reported scores. Each run's `expert_load` (summary) is read too: a weak balance that wins only because one
  expert takes over is noted. The ResNet-50 baseline on the same data is 20a.
- **Afterwards:** if a cell other than the default wins, the main MoE runs are rerun with it under new row names;
  the old runs and their results are kept as they are (naming to be agreed).
- **Status:** in the table (2026-12-08), not run yet. Needs 20d seed 0 for the default cell.
- **Where:** `configs/baselines/experiments.yaml` (row 23), `baselines/table.py` (`moe: nudge, balance_weight`),
  `baselines/collect.py` (labels them in the results), `tests/test_baselines.py`.

### 13.12 Pick log for 13.11
_(to fill once row 23 and 20d seed 0 are done: the 9 ES-tune auto scores, each run's expert_load, the pick and why)_

### 13.13 The MoE on v1 / v2 / v3 of our flaws: 2 seeds (2026-12-08)
- **Decision:** 20d (v1), 21d (v2) and 22d (v3) train seeds 0 and 1 (20d was seed 0 only, 21d and 22d had 0-2), so
  the MoE compares the three flaw versions on the same 2 seeds. Their baselines (a / b / c) keep 3 seeds.
- **Why:** to see whether the more realistic flaws help the MoE as well as the single models, at a lower GPU cost.
- **Run:** after the v2 / v3 sets are exported, `ONLY=21d`, `ONLY=22d` and `ONLY=20d_s1` (each row's 2 seeds side by
  side). The router ignored the camera settings in most runs so far (upper bound = ES-test manual), so these
  answer "does the data help the MoE", not "does the camera-aware part work".
- **Where:** `configs/baselines/experiments.yaml` (rows 20-22), `tests/test_baselines.py`.
- **Update (2026-12-08): 3 seeds.** 20d, 21d and 22d now train seeds 0, 1 and 2, like their baselines (a / b / c)
  and every other row, so the MoE's flaw-version comparison is a 3-seed mean like the rest of the table. 3 more MoE runs: 20d_s2, 21d_s2, 22d_s2. Run: `ONLY=21d`, `ONLY=22d` (all 3 seeds) and
  `ONLY=20d_s` (seeds 1 and 2; seed 0 is done and skipped).

## 14. BLV flaws on the real ES photos: row blv (2026-12-08)

### 14.1 The data
- **Decision:** a new row, `blv`: clean Tiny (`--mode clean`), no extra data, and the real ImageNet-ES training photos
  (manual + auto) with framing, blur, rotation and obscured added (`--es-flaws blv`). Each flaw is rolled on its own at
  the rate VizWiz photos show it, so some photos get several flaws, like real photos taken by blind and low-vision users.
  New flaws are drawn every time a photo is loaded (every epoch). The flaws are made by the current flaw model (v3,
  `configs/baselines/flaw_model.json`), geometric first and then blur (`apply_flaws`). The photos keep their real
  camera settings, so the training data has camera conditions and BLV flaws together. Only the ES **training** photos
  get flaws: ES-tune and ES-test are never damaged. Each photo's flaws are recorded in `info["flaw"]` (`clean`,
  `blur+framing`, ...).
- **Rates:** counted on the VizWiz flaw split's **fit** photos (`baselines.flaw_split`: no test photo or near-duplicate),
  over the photos whose flags are known. The share flagged with each of FRM / BLR / ROT / OBS is saved in
  `configs/baselines/es_blv_rates.json` by `python -m baselines.es_flaws`. Not `VIZWIZ_COUNTS` (augment.py): those
  were counted on the test photos. The rates first proposed (framing 0.525, blur 0.354, rotation 0.156, obscured
  0.024) are in the same proportions as those test counts, so the fit-split count replaces them. Training refuses to
  start without the JSON.
- **Why:** rows 2-22 damage only Tiny and leave the real photos clean, so no training image has a real camera
  condition and a BLV flaw at once, as VizWiz photos do.

### 14.2 The runs
| Run | Model | Question |
|---|---|---|
| blv_a | ResNet-50 | the baseline on this data |
| blv_d | MoE, default (13: router, settings + KL, load balancing 0.01, nudge 0.01) | does the MoE beat ResNet-50 here? |
| blv_t | blv_d + flaw teacher | does telling the router which flaw a photo has help? |

- 3 seeds each, wave 2. Named `blv_*`, not 24a/d: the plan's `ONLY=4d` would also pick 24d. `ONLY=blv` runs the row.
- **Flaw teacher** (`--moe-flaw-teacher`, `moe: {flaw_teacher: true}`): a router loss (weight `--moe-flaw-weight`,
  0.1 as 9c) pushing ES photos with different flaws to different experts: clean -> e0, blur -> e1, framing -> e2,
  rotation / obscured -> e3. A photo with several flaws has its target spread evenly over its distinct experts
  (blur+framing: 1/2 e1, 1/2 e2; rotation+obscured: all e3). Soft cross-entropy against the student's (f = 0)
  full 4-way gate softmax. Only ES photos get a target: clean Tiny (half of every batch) has none, so the
  teacher doesn't send half of each batch to e0 against the load balancing (decided 2026-12-08). This is a new
  mapping, apart from 9c's (clean / light / blur / geometry).
- **Expert usage per epoch** (every MoE run, `history.json` -> `routing`): `expert_load` (share of top-2 slots), and
  `top1_by_group` (ES photos as `es:<flaws>`). With BLV flaws, also `es_top1_by_flaw` (each single flaw),
  `es_top1_by_capture` (auto / manual) and `teacher_hit`: the share of ES photos whose top-1 expert is one the
  teacher's mapping gives them. It is measured in blv_d too, so the two compare. The log prints the load each epoch.
- **Run:** remote UI: Experiments → Tiny ImageNet baselines → Run the plan → **BLV flaws on ES only** (`ONLY=blv`);
  Progress / Attach show it, Results copies the table. The plan counts the rates first (step `es_rates`, `python -m
  baselines.es_flaws`) when `configs/baselines/es_blv_rates.json` isn't there yet. From a shell: `ONLY=blv
  scripts/baselines_plan.sh`.
- **Where:** `baselines/es_flaws.py`, `baselines/data.py` (`ESIndexed(flaw_rates=)`), `baselines/train.py`
  (`--es-flaws`, `--es-flaw-rates`, `--moe-flaw-teacher`), `baselines/moe.py` (`moe_loss(flaw_teacher=)`,
  `RoutingStats`), `baselines/table.py` (`es_damage`, `moe: flaw_teacher`), `baselines/collect.py` (labels),
  `configs/baselines/experiments.yaml` (row blv), `scripts/baselines_plan.sh` (step `es_rates`),
  `tools/remote-cli/src/actions.ts` (the menu entry), `tests/test_baselines.py`.

## 15. Every reported run on 3 seeds (2026-12-09)
- **Decision:** 14d, 15d and 16d (the MoE on rows 14-16's clean data) now train seeds 0, 1 and 2, like their baselines
  (a / b / c). Every trained run in the table now has 3 seeds except row 23's tuning grid (tune1-8), which stays on
  seed 0.
- **Why:** these MoE runs are reported next to 3-seed baselines, and one seed can't be compared fairly with a 3-seed
  mean ± std. The grid only chooses a setting and isn't a reported result: it is chosen on seed 0 (13.11). If a
  cell other than the default (20d, already on 3 seeds) wins, only that cell gets seeds 1 and 2.
- **Run:** `ONLY=14d`, `ONLY=15d`, `ONLY=16d` (seed 0, where it's done, is skipped). 6 more MoE runs.
- **Where:** `configs/baselines/experiments.yaml` (rows 14-16), `scripts/baselines_plan.sh` (header comment),
  `tests/test_baselines.py`.

## 16. Routing on classes never seen: row unseen (2026-12-09)
- **Question:** does the router follow how a photo was taken (its flaw, its camera condition) rather than its class?
  Every MoE so far trained on all 200 classes, so a router that splits photos by flaw could still be splitting them
  by class.
- **Decision:** row `unseen`: row blv's two MoEs (`unseen_d` the default, `unseen_t` with the flaw teacher), the same
  data (clean Tiny, BLV flaws on the ES training photos), but without the 55 classes VizWiz shares with Tiny
  (`classes: no_vizwiz`, `--classes no_vizwiz`): Tiny training and held-out, the ES training photos and ES-tune all
  keep only the other 145, so neither training nor the choice of best.pt sees the 55. 3 seeds each, wave 2 (6 MoE runs).
- **Evaluation (routing only):** `python -m baselines.expert_check --rows blv_d blv_t unseen_d unseen_t --seed 0 1 2
  --classes 55 --vizwiz` (into `expert_check_55/`). On photos of the 55 only: ES-tune in full (clean, by camera
  condition), ES-tune with fixed BLV flaws (es_blv), Tiny held-out with fixed damage, and the real VizWiz photos
  (their quality flags as the flaw; unflagged photos left out of it). Per set, the router's top-1 against flaw,
  camera condition (capture / light / setting) and class: NMI, I / H(E) and **above chance**, (I - the mean I of 200
  shuffles) / H(E). Labels are compared by above chance, as plain NMI rises by chance with the number of values (55
  classes against 4 experts). blv_d / blv_t (trained on all 200) on the same photos are the control.
- **Reading it:** the routing depends on how the photo was taken if, for unseen_*, flaw and camera are well above
  chance, class is near 0, and the numbers are close to blv_*'s. If unseen_* routes the 55 much less by flaw than
  blv_* does, the router was partly using the class.
- **Accuracy:** the classifier never learnt the 55, so it has no VizWiz score (baselines.test refuses it; the plan
  leaves the VizWiz tests out for these runs) and its ES-test is scored on the 145 only, guesses limited to them
  (`n_classes` in test_summary.json; "145 classes: no VizWiz class" in the table's training data). Not a row for the
  main accuracy comparison.
- **Run:** `ONLY=unseen` (needs the BLV rates, as row blv), then the expert_check line above once blv_* and unseen_* are
  done.
- **Where:** `baselines/data.py` (`CLASS_SETS`, `class_subset`), `baselines/train.py` (`--classes`),
  `baselines/test.py`, `baselines/table.py` (`classes`), `baselines/collect.py` (the label),
  `baselines/expert_check.py` (`--classes 55`, `--vizwiz`, section 5), `configs/baselines/experiments.yaml` (row unseen),
  `scripts/baselines_plan.sh` (test step), `tests/test_baselines.py`.

## 17. ResNet-50 + FiLM: the experts or the settings? Row film (2026-12-09)
- **Question:** if the MoE beats ResNet-50, is that its experts, or only the camera settings it trains with? The MoE
  itself needs no FiLM: it already reads the settings, through the router's embedding (13). This is a baseline for it.
- **Decision:** a new model, `resnet50_film` (`baselines/film.py`): ImageNet ResNet-50 with the MoE's settings
  embedding (the same code, `MoE.embed`: an MLP over log2 ISO / shutter / aperture, a learned "missing" vector when
  they're unknown), applied as FiLM after layer3 and after layer4 (features x (1 + gamma) + beta, per channel).
  gamma and beta start at 0, so the untrained model is exactly ResNet-50: any difference from row 2a comes from the
  settings.
- **Trained like the MoE:** photos with settings go through twice, a teacher that reads them and a student that
  doesn't; CE on both plus KL(teacher || student) on the class outputs (the MoE's recipe without its router terms).
  `--film-settings dropout` is 9b's version. Every score is the student's, **without settings**, as the MoE's (VizWiz
  has none); ES-test manual with the settings read is its upper bound, never a result, as the MoE's.
- **Row:** `film_a`, on row 2's data (our damage on Tiny + ES), 3 seeds, compared with 2a, 2d and 9a. **Optional**:
  built ready, not run by the default plan. Run it with `OPTIONAL=1 ONLY=film`. Other data: change its `trains_on`
  / `damage` in the YAML. GPU: up to 2 at once, never next to a ResNet-152. No other row changes.
- **How to read it later** (first compare 2d and 9a, means over 3 seeds):
  - **2d ≈ 9a** (the MoE does as well without settings): the settings don't help, so film_a isn't needed; leave it
    unrun. The MoE's gain over 2a, if any, comes from the experts and the router.
  - **2d clearly above 9a** (the settings help the MoE): run film_a.
    - **film_a ≈ 2d**, both above 2a: a single network uses the settings as well as the MoE does. The gain is the
      settings, not the experts.
    - **film_a ≈ 2a**, 2d above both: the settings only help inside the MoE. The experts / router are what make
      them useful: the result that supports the MoE.
    - **film_a above 2d:** the settings help more without experts; the MoE isn't the best way to use them.
  - Read "≈" against the seeds' spread (std over 3 seeds); a gap inside it is no difference. Compare on ES-test auto
    and VizWiz (the reported scores), not on the upper bound.
- **Where:** `baselines/film.py`, `baselines/models.py` (`resnet50_film`, `SETTINGS_MODELS`), `baselines/train.py`
  (`--film-settings`), `baselines/test.py` (upper bound), `baselines/collect.py` (label), `baselines/progress.py`
  (time guesses, upper bound), `configs/baselines/experiments.yaml` (row film, GPU limits),
  `scripts/baselines_plan.sh` (upper bound), `tests/test_baselines.py`.

## 18. VizWiz QA only: real BLV photos instead of Tiny + ES. Row vizqa (2026-12-09)
- **Question:** what do real photos taken by blind and low-vision people do on their own? ResNet-50 (`vizqa_a`) and
  MobileNetV3 (`vizqa_c`) fine-tuned from ImageNet on VizWiz QA photos alone: no Tiny, no ES, no damage of ours (the
  photos have their own real flaws). 3 seeds each, wave 2, run by the default plan (`ONLY=vizqa` for just this row).
- **The photos:** every VizWiz photo (VQA train / val / test images) minus **every VizWiz-Classification photo** (all
  8,900, not just the 2,397 we score), by name and by dHash (<= 6 bits differ: the retakes of the same thing VizWiz
  users often take). The same rule and the same code as the CycleGAN's `vizwiz_pool` (`generation.gan.index`,
  `configs/generate/cyclegan_vizwiz.yaml`), and its 5% tune share is kept apart. `baselines.test` also refuses to
  score VizWiz if any test photo is in `vizwiz_qa.csv`.
- **The labels (decided 2026-12-09):** the QA photos have questions and answers, not classes. An untouched ImageNet-1K
  ResNet-152 (torchvision's weights, nothing of ours) labels each one. A photo is **kept when its top-1 over all
  1,000 ImageNet classes is one of the 200 Tiny classes with probability >= 0.5**; its label is that class. The rest
  are dropped. **0.5 was fixed before any run and is never tuned:** choosing it on VizWiz-Classification would leak
  the test set. Rejected: labels from the QA answers (few answers name a Tiny class; needs the VQA annotations) and
  label-free adaptation (BatchNorm / self-supervised; a different question). Expect a small share kept: only ~27% of
  VizWiz-Classification photos have a Tiny class at all, and the teacher is unsure on blurred / badly framed photos,
  so the kept photos lean towards the clearer ones. Made once by `python -m baselines.vizwiz_qa` (the plan's
  `vizqa_labels` step): `vizwiz_qa.csv` (kept), `vizwiz_qa_all.csv` (every photo, the teacher's answer),
  `vizwiz_qa.json` (counts).
- **Training:** `--train-data vizqa`, `--mode clean`, plain models only (the photos have no camera settings, so no
  MoE / FiLM). One epoch = one pass over the kept photos. best.pt still by ES-tune auto, like every row; tested as
  every row (ES-test auto, VizWiz, ES-test manual).
- **How to read it** (means over 3 seeds; a gap inside the seeds' spread is no difference):
  - **VizWiz, against 1a / 1c (ImageNet, untouched) and 14a / 14c (clean Tiny + ES):** this is the row's number.
    - **vizqa above 14:** in-domain BLV photos help VizWiz more than Tiny + ES, even with noisy labels. Then rows 2-22's
      synthetic damage has to beat this to be worth it, and "real BLV photos + ours" becomes the next row to try.
    - **vizqa ≈ or below 1:** the teacher's labels add nothing past ImageNet. The model mostly learnt to copy the teacher
      (the student can't beat a teacher on the same photos), so the result says more about the labels than about
      BLV photos.
    - **vizqa between 1 and 14:** BLV photos help a little, but Tiny + ES's clean labels help more.
  - **VizWiz per flaw** (`baseline_results_vizwiz_flaws.csv`): whether it helps on blur / framing (the flaws it has
    seen) more than on the rest. As the kept photos lean towards the clearer ones, a gain only on clean photos means
    the flaws weren't learnt.
  - **ES-test:** expected below 14 (no ES photos in training). A large drop means the model fitted to VizWiz's look;
    it's not a failure of the row.
  - Check the counts in `vizwiz_qa.json` first: with few kept photos or few classes covered (VizWiz shows a narrow
    set of objects), a poor score can just be too little data.
- **Where:** `baselines/vizwiz_qa.py`, `baselines/data.py` (`vizqa_from_index`), `baselines/train.py`
  (`--train-data vizqa`), `baselines/test.py` (the leak check), `baselines/table.py` (source `vizwiz_qa`, trained on
  alone), `baselines/collect.py` (label), `configs/baselines/experiments.yaml` (source and row vizqa),
  `scripts/baselines_plan.sh` (step `vizqa_labels`), `tests/test_baselines.py`.

## 19. Hard flaw routing: row hard (2026-12-09)
- **Question:** does forcing each ES photo to its flaws' experts in training beat pulling the router there (blv_t) or
  giving it no flaw labels (blv_d)? Asked after 9c and blv_t (seed 0) showed no gain from soft labels: was the push too
  weak (weight 0.1, against load balancing), or do flaw labels not help routing at all?

### 19.1 Routing types
How the gates are set for each kind of MoE run. Every test is the same: the router alone, f = 0 (no settings, no
labels), except the ES-test manual upper bound (13.4).

| Type | Runs | Gates in training | Labels the router sees |
|---|---|---|---|
| Learned (unsupervised) | 2d-5d, 14d-16d, 20d-22d, tune1-8, blv_d, unseen_d, 9a, 9b | the router's top 2 | none |
| Fixed | 8 | all 4 at 1/4, no router | none |
| Soft, hand labels | 9c | the router's top 2 | a router CE (weight 0.1) to one expert per named flaw of ours: clean e0, dark / bright e1, blur e2, framing / rotation / obscured e3 |
| Soft, flaw teacher | blv_t, unseen_t | the router's top 2 | a router soft CE (weight 0.1) to each ES photo's BLV flaws: clean e0, blur e1, framing e2, rotation / obscured e3, several flaws spread evenly |
| **Hard** | **hard_t** | **ES photos with known BLV flaws: only their flaws' experts (the flaw teacher's mapping and split); every other photo: the router's top 2** | **a router soft CE (weight 1) to the same assignment, so it can route alone at test** |

- **Soft:** the labels add a loss and the router still decides. It can ignore the push when CE or load balancing pull
  harder, and the experts train on whatever the router picks.
- **Hard:** the labels decide in training. Each expert trains only on its flaw's ES photos (and on the Tiny photos the
  router sends it). The router learns the labels but never steers training of the labelled photos itself.

### 19.2 The run
| Row | MoE | Trains on | Seeds | Question |
|---|---|---|---|---|
| hard_t | hard flaw routing (`moe: {flaw_routing: hard}`, `--moe-flaw-routing hard`) | row blv's: clean Tiny + ES with BLV flaws (14.1) | 3 (wave 2) | Hard vs soft (blv_t) vs no labels (blv_d) |

- **Forced gates:** `baselines.es_flaws.teacher_targets` gives each ES photo its target (clean → e0, blur → e1,
  framing → e2, rotation / obscured → e3; flaws on k experts: 1/k each). Those are the photo's gate weights, so one
  flaw runs 1 expert, blur+framing runs 2 at 1/2, and three distinct experts run 3 at 1/3 (more than the usual top 2).
  The settings teacher pass (13.5) uses the same forced gates. Photos without a target (clean Tiny) use the router.
- **Router:** soft CE to the assignment on its full 4-way softmax, weight 1 (`HARD_ROUTE_WEIGHT` in `baselines/moe.py`),
  ten times the soft runs' 0.1: here it is the router's only signal on these photos, and it has to route alone at test.
  The gate KL (13.5) still applies.
- **Load balancing:** only on the photos the router routes. The forced photos follow their labels; balancing them
  would fight the router CE.
- **Not with** fixed gates, `flaw_labels` or `flaw_teacher`; needs `es_damage: [blv]` (`baselines.table` and
  `baselines.train` refuse otherwise).
- **Named hard_*:** no other run's name contains it (the plan's `ONLY=` matches by substring); `ONLY=hard` runs the row.
- **How to read it** (means over 3 seeds; a gap inside the seeds' spread is no difference):
  - **hard_t above blv_d and blv_t:** flaw-specialised experts help once they really get their flaw's photos; the soft
    runs' push was too weak.
  - **hard_t ≈ blv_d:** flaw labels don't help routing, hard or soft.
  - **hard_t below blv_d:** the train / test gap: the experts learnt on perfect routing that the router doesn't
    reproduce at test. Check `teacher_hit` in `history.json` (training) and `expert_check` on es_blv (a high NMI there is
    the router copying its labels, a sanity check, not a finding): a low hit rate explains a drop.
  - Routing: `python -m baselines.expert_check --rows blv_d blv_t hard_t --seed 0 1 2`.
- **Where:** `baselines/moe.py` (`flaw_routing`, `head(force=)`), `baselines/train.py` (`--moe-flaw-routing`),
  `baselines/table.py` (option `flaw_routing`), `baselines/collect.py` (label "moe (hard flaw routing)"),
  `baselines/expert_check.py` (sanity note), `configs/baselines/experiments.yaml` (row hard),
  `scripts/baselines_plan.sh` (row list), `tests/test_baselines.py`.

## 20. Expert collapse: row cfix (2026-12-09)
- **Problem:** one expert takes nearly every photo. Each expert starts with a new random 200-class head; at the start
  whichever is a little better gets picked, so it's the one that trains, gets better and is picked again. The others
  never get enough training to compete. The Switch load-balancing loss at 0.01 (or 0.05, row 23) is far too weak to stop it.
- **Question:** which fix keeps all 4 experts in use, and does the MoE score better for it?

### 20.1 The fixes (all off by default: every other row is unchanged)
| Fix | Option (`moe:` / `baselines.train`) | What it does |
|---|---|---|
| Warm-up with equal gates | `warmup_epochs` / `--moe-warmup-epochs N` | The first N epochs train every expert at 1/4 (the fixed-gate path of row 8: no router, settings or balancing), then the router takes over. `best.pt` is only chosen from the epochs after (a warm-up epoch's router is untrained); those epochs are marked `"warmup": true` in `history.json`. |
| Stronger balancing + importance | `balance_weight`, `importance_weight` / `--moe-importance-weight` | Balance 0.5 instead of 0.01, plus Shazeer et al. (2017)'s importance loss: CV² of each expert's summed gate probability over the batch (0 when even, 3 when one expert takes all). Unlike the Switch loss, all of it is differentiable through the router. |
| Noisy routing | `router_noise` / `--moe-router-noise σ` | Gaussian noise (σ) on the router's logits before the softmax and top 2, training only; one draw per photo, shared by its teacher and student passes so the gate KL (13.5) doesn't measure noise. |
| One shared head | `shared_head` / `--moe-shared-head` | The 4 experts share one 2048 → 200 layer (the same module in each, so an expert still answers alone for `expert_check` / `gradcam`). It is linear and the top-2 weights sum to 1, so blending logits = blending features, then the one layer. 1.2M fewer parameters. Saved in the checkpoint's `model_kwargs`, so tests rebuild it. With it, `grad_norm` per expert counts its layer4 only (the shared layer would be in every expert's). |
| Capacity limit | `capacity` / `--moe-capacity c` | No expert takes more than ⌈c × B × 2 / 4⌉ of a training batch's top-2 slots. Rank by rank, an expert serves the photos that want it most first; a photo whose choice is full goes to its next-ranked expert with room. c ≥ 1 (below 1 the slots can't all fit). Training only: a test photo never depends on its batch. |

- **Warm-up of 1 epoch (of 5), confirmed with the user:** OneCycle (`pct_start` 0.1) peaks halfway through epoch 1, so
  the warm-up gets ~700 dense steps near the top learning rate. The point is a fair start for every head (a linear
  layer on pretrained features learns most of what it can in one epoch), not trained experts; 2 epochs would leave the
  router only epochs 3-5, at a lower rate. If the heads are still clearly weak after epoch 1 (`expert_check` solo
  accuracy), a 2-epoch run is added.
- **Reverses 13 (2026-12-02) "no noisy gating"** for this row only: the nudge alone didn't break the symmetry.
- **Not with** fixed gates (no router to warm up, balance, add noise to or cap); `baselines.table` and `baselines.train`
  refuse it.

### 20.2 The runs
Row 23's data (clean Tiny + ES + row 5's 90k hand-damaged copies, v1), where 20d is the default MoE; seed 0, wave 2;
`compare_with: [20d, 20a]`.

| Run | Options |
|---|---|
| cfix_warm | warm-up 1 epoch |
| cfix_bal | balance 0.5 + importance 0.5 |
| cfix_noise | router noise σ = 1 |
| cfix_shared | shared head |
| cfix_cap | capacity 1.25 |
| cfix_all | warm-up 1 + shared head + balance 0.5 + importance 0.5 |

Named `cfix_*`: no other run's name contains it (the plan's `ONLY=` matches by substring); `ONLY=cfix` runs the row.
6 MoE runs, ~1.3 h each, 2 at a time: ~4 h.

### 20.3 Decided before any run finishes
- **Healthy routing:** every expert gets ≥ 10% of the top-2 slots (`expert_load`, last epoch) and, after the warm-up,
  no expert's mean `grad_norm` stays below 10% of the largest.
- **Specialised:** `expert_check` gives every expert a non-trivial solo accuracy, and the top-1 choice differs by flaw
  group (NMI above its shuffled baseline).
- **Worth adopting:** healthy **and** ES-tune auto (best.pt, the pick's metric, 13.7) ≥ 20d seed 0's. Never chosen on a
  test set.
- **If one wins:** only that config gets seeds 1-2 (as row 23, 15). It becomes the default MoE only after asking the
  user: that would mean retraining 2d-5d, 8, 9a-c, 14d-16d, 20d-22d, blv / unseen / hard.
- **Where:** `baselines/moe.py` (`shared_head`, `dense`, `importance_loss`, `capacity_top_k`, head `noise` / `capacity`),
  `baselines/train.py` (`--moe-warmup-epochs`, `--moe-importance-weight`, `--moe-router-noise`, `--moe-shared-head`,
  `--moe-capacity`), `baselines/table.py` (the five options), `baselines/collect.py` (Model label),
  `configs/baselines/experiments.yaml` (row cfix), `tests/test_baselines.py`.
