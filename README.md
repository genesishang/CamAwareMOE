# CamAwareMOE

CS 534 Final Project.

Camera-aware mixture-of-experts image classification for
[VizWiz-Classification](https://vizwiz.org/tasks-and-datasets/image-classification): photos
taken by blind people, labelled with 200 ImageNet classes. The goal is to beat a ResNet-50
baseline with a shared ResNet backbone, expert heads specialised for image-quality issues
(blur, poor lighting, rotation, framing, occlusion), and a router that weighs the experts.

Status: **synthetic data generation** (FLUX img2img from real VizWiz photos, and two GANs) and the **training/evaluation
framework** (any torchvision model, as-is or fine-tuned, scored on VizWiz-Classification and
ImageNet-ES) are implemented. The Tiny ImageNet baselines (`baselines/`) damage their training images
on the fly (`baselines/augment.py`). The MoE (`baselines/moe.py`, EXPERIMENT_CHOICES.md 13) is built and in the
baselines plan, not run yet.

## Repository layout

```
generation/               synthetic images with FLUX img2img (sources, manifest, generate, filter);
                          separate from the MoE package, imports its class list and utils (also
                          installed by `uv sync`)
  gan/                    GAN-made images from Tiny ImageNet: ImageNet-ES style (with camera
                          settings) and VizWiz style (CycleGAN)
baselines/                plain classifiers on the 200 Tiny ImageNet classes (MobileNet baselines,
                          ResNet-50 + synthetic sets, WiSE-FT); their own label space and splits
EXPERIMENT_CHOICES.md     why the experiments are set up the way they are (decision log)
src/camawaremoe/          the package (installed by `uv sync`)
  classes.py              the 200-class label space shared by every dataset
  class_descriptions.json   per-class ImageNet index, WordNet id, category, prompt detail and settings
  data/                   datasets (synthetic, VizWiz-Classification, ImageNet-ES, Tiny ImageNet), transforms
  models/                 build_model(cfg): torchvision models + 200-class head (the MoE is baselines/moe.py)
  train/                  python -m camawaremoe.train --config <experiment>: fine-tune + evaluate;
                          python -m camawaremoe.train.run_all: every experiment, then the report
  eval/                   the shared evaluation; report.py collects results into results/summary.csv
  utils/                  paths, config loading, JSONL I/O, device
configs/                  YAML configs: generate/, data/, model/, train/, experiments/ (see configs/README.md);
                          baselines/camera_model.json
results/                  comparison tables from eval/report.py, and mobilenet_baselines/ (in git; runs
                          themselves are not)
tests/                    fast CPU tests: `uv run pytest`
scripts/                  remote (terminal UI launcher), remote_full_run.sh, remote_experiments.sh,
                          sync_to_remote.sh, download_*.sh, gan_pipeline.sh, slurm_gan.sh,
                          baselines_plan.sh, remote_baselines.sh, slurm_cls.sh
tools/remote-cli/         terminal UI for running generation and experiments on the remote GPU machine (Node)
notebooks/                exploration only; no code other modules depend on
data/                     datasets and runs (not in git): each folder has a README saying what goes
                          there and which command fills it; start at data/README.md
```

**Data is never in git.** Everything large (generated images, datasets, checkpoints, run
outputs) lives under the data root: `$CAMAWAREMOE_DATA_ROOT`, default `<repo>/data/`.
Relative data paths in configs are resolved against it.

## Setup

```bash
uv sync                      # creates .venv with Python 3.12 (.python-version) and installs the package
uv run pytest                # should pass on any machine, no GPU needed
```

On the Linux / RTX 5090 machine:

1. **Python with headers.** `torch.compile` needs Python's C headers. Use a uv-managed Python:
   `uv venv --python 3.12 --managed-python && uv sync`.
2. **Driver.** `pyproject.toml` pulls PyTorch built for CUDA 13.2 (`cu132`) on Linux. The
   "CUDA Version" in `nvidia-smi` must be ≥ 13.2. If it's lower, update the driver, or change
   the index URL in `pyproject.toml` to `.../whl/cu130` (torch 2.14) or `.../whl/cu128`
   (torch 2.11, the oldest supporting Blackwell / RTX 50xx), lower the `torch`/`torchvision`
   minimums to match, and run `uv lock`.
3. **Check:** `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"`
4. **System RAM ≥ 48 GB.** The FLUX pipeline is held in RAM while parts swap on/off the GPU.

## Evaluation data: ImageNet-ES

[ImageNet-ES](https://huggingface.co/datasets/edw2n/ImageNet-ES) (CVPR 2024) re-photographs Tiny
ImageNet images with a real camera under 2 lightings and many exposure/ISO/shutter/aperture
settings: real camera shifts to test robustness on. `scripts/download_imagenet_es.sh` (or
**Datasets → ImageNet-ES** in the remote UI) downloads the 26.3 GB zip and extracts es-val (139k images) and
es-test (65k) into `<data root>/imagenet_es/`. It needs ~54 GB at peak, and the zip is deleted
afterwards. It's resumable, and `--status` shows what's there. Labels are the WordNet-id folders.
55 of its 200 classes are ours: `camawaremoe.data.imagenet_es.scan()` reads every image with
its lighting, camera setting and our class index (None for the other 145).
`uv run python -m camawaremoe.data.imagenet_es` prints a summary. es-test is for final evaluation
only. es-val can be trained on (`configs/data/es_val_train.yaml`): split 90/10 by source photo, with
any photo es-test also has dropped.

## Tiny ImageNet

[Tiny ImageNet](https://cs231n.stanford.edu/) (CS231n) has 200 ImageNet classes at 64×64: 100k
train and 10k val photos. `scripts/download_tiny_imagenet.sh` (or **Datasets → Tiny ImageNet** in
the remote UI) downloads the 248 MB zip and extracts train and val into `<data root>/tiny_imagenet/`;
the unlabelled test split is skipped. It's resumable, and `--status` shows what's there. Only 55 of
its 200 classes are ours (30k images), the same 55 as ImageNet-ES, so it adds few labelled images;
the rest can serve where no class label is needed. `camawaremoe.data.tiny_imagenet.scan()` reads
every image with its WordNet id and our class index (None for the other 145);
`uv run python -m camawaremoe.data.tiny_imagenet` prints a summary.

## Running on the remote GPU machine

The easiest way is the terminal UI. From the repo root on your laptop:

```bash
scripts/remote
```

It connects (password once per session), copies the code, sets up Python, runs a sample with
a live progress bar and opens the contact sheet, starts the full run in tmux, and shows live
status (img/h, ETA, VRAM). Press `?` inside for help. See `tools/remote-cli/README.md`.

## Synthetic data generation

Generates ~100k VizWiz-style photos of the 200 classes with FLUX.1-schnell image-to-image
(`configs/generate/schnell_i2i.yaml`, writes `synthetic/schnell_i2i_v1`). Each image starts from
a real blind-user photo, noised to a strength of 0.5/0.65/0.8, so it keeps that photo's camera
look and quality issues while the prompt (subject and setting only) draws the class into it.
Every manifest row carries its source's VizWiz-QualityIssues votes (`source_flaws`).

| Step | Command | What it does |
|---|---|---|
| Sources | `uv run python -m generation.sources` | Prepares the source photos (VizWiz-QualityIssues train + val, minus every VizWiz-Classification test photo): `sources/sources.jsonl`. Does nothing if already prepared. |
| Manifest | `uv run python -m generation.manifest` | Writes every image's spec (id, class, prompt, seed, source, strength) to `manifest.jsonl` before any GPU work. Deterministic. |
| Generate | `uv run python -m generation.generate` | FLUX on the GPU. Resumable: skips images that already exist. |
| Filter | `uv run python -m generation.filter` | CLIP (ViT-L/14) zero-shot over all 200 classes: keeps images whose true class is top-5, drops near-duplicates, keeps the best 500/class, moves the rest to `rejected/`. Idempotent. |
| Top up | `uv run python -m generation.topup --target 300` | After the filter: generates more images for every class below the target (from `counts.csv`'s pass rates), keeps those that pass the same CLIP check, adds them to `images/`, deletes the rest. Resumable; `--dry-run` shows the plan. Before any experiment only (it changes the run in place). |
| Contact sheet | `uv run python -m generation.contact_sheet` | Grid of images per class for visual review. |
| ResNet-50 check | `uv run python -m generation.check_resnet` | Diagnostic: per class, how often an ImageNet ResNet-50 puts the true class in its top-5. Low = the class is drawn in a way ImageNet doesn't recognise. |

Every step takes `--config` (default `configs/generate/schnell_i2i.yaml`); the remote UI and
`remote_full_run.sh` run sources, manifest and generate in order.

- **Source data.** Get it first with `scripts/download_vizwiz.sh` (or **Datasets → VizWiz** in the
  remote UI). It needs ~30 GB of disk at peak and is resumable; `download_vizwiz.sh val test` gets
  only those splits, `--status` shows what's there, and messages go to `vizwiz/download.log`. It
  creates, under the data root:

  ```
  vizwiz/images/{train,val,test}/VizWiz_*.jpg     all VizWiz images (23,431 / 7,750 / 8,000)
  vizwiz/quality_issues/{train,val,test}.json     VizWiz-QualityIssues (flaw votes for train/val)
  vizwiz/classification/annotations.json          VizWiz-Classification: the 8,900 test image names
  vizwiz/classification/ground_truth.json         their labels and quality flags (local evaluation)
  ```

- **VizWiz-Classification images are VizWiz photos too:** 7,147 of them are in train/val. The
  sources step removes every one of them by name, plus any source whose perceptual hash matches
  a test image. `excluded.jsonl` lists what was removed and why, and the step refuses to run
  without the Classification list, so test photos can never end up in training data.
- **Source classes.** Each source is currently paired with a random class. To see how many
  sources could instead be redrawn as their own class, `uv run python -m generation.label_sources`
  (after the sources step) guesses each source's class with the filter's CLIP model and reports,
  per confidence cut-off, how many classes get enough photos. It writes `source_labels.jsonl`,
  `source_class_counts.csv` and a contact sheet next to `sources.jsonl`, and changes nothing else.
- **Prompts are frozen.** A test pins the manifest, so prompts, seeds and strengths can't change
  under a run in progress.
- `--pilot` works on the config's pilot classes (10 classes × 10 images) in `<output>/pilot/`.
- `generate --limit N` stops after N images; `--dry-run` shows pending work without the model.
- `filter --no-move` reports pass rates without moving files.

```bash
# Pilot, then review the contact sheet before the full run
uv run python -m generation.sources
uv run python -m generation.manifest --pilot
uv run python -m generation.generate --pilot
uv run python -m generation.contact_sheet --pilot

# Full run (115k = 575/class, filtered to 500/class), in tmux so it survives logout
tmux new -s gen
uv run python -m generation.manifest
uv run python -m generation.generate     # re-run the same command to resume
uv run python -m generation.filter
uv run python -m generation.topup --target 500   # optional: fill classes the filter left short
```

On a terminal (e.g. in tmux) `generate` shows a live progress bar with img/h, ETA and peak VRAM.
Progress is also written to `generate.log` every 1,000 images and to `progress.json` after every
batch. The first batch is slow while `torch.compile` compiles. If the rate is low and VRAM
allows, raise `batch_size`. If compile fails, set `compile: false`. Classes are interleaved, so
stopping early still gives a balanced dataset.

`class_descriptions.json` decides what each class looks like in the prompts (e.g. ImageNet's
`pot` is a flowerpot, `Windsor tie` is a necktie): `detail` (a string, or variants with their
own settings) and `settings`. Review it before large runs. `generation/prompts.py` holds the
prompt components per category.

### Output: `<data root>/synthetic/schnell_i2i_v1/`

```
images/<idx>_<class>/    kept images (JPEG q95): the training set
rejected/<idx>_<class>/  filtered-out images (never deleted)
sources/                 prepared source photos + sources.jsonl (flaw votes), excluded.jsonl
manifest.jsonl           every planned image: id, class, prompt, seed, source photo + flaws, strength
metadata.jsonl           manifest + clip_score, clip_rank, kept, reject_reason (written by the filter)
counts.csv               per-class generated / kept / rejected / pass rate
generation_config.json   config, model commit, sources hash, library versions, GPU (one entry per start)
generation_log.jsonl     per-image timing
progress.json            live progress (state, done/total, img/h, ETA, VRAM), rewritten every batch
generate.log             progress log
clip_cache.npz           cached CLIP embeddings (fast re-filtering)
```

Changing the config or prompt code changes the manifest. `manifest` refuses to overwrite a
different existing manifest without `--force`, so a run in progress can't silently switch
prompts.

## GAN-made data

Two GANs turn clean Tiny ImageNet photos into real-camera-looking ones (`generation/gan/`). These are the versions
we use; GAN 1 v1 (30 epochs, no snapshots) and GAN 2 v2 (weaker identity loss) were removed (EXPERIMENT_CHOICES.md 3.12):

| | `configs/generate/gan_es_v2.yaml` | `configs/generate/cyclegan_vizwiz.yaml` |
|---|---|---|
| Learns from | **Paired** ImageNet-ES es-val photos and their originals, with known camera settings | **Unpaired** Tiny ImageNet and VizWiz photos |
| Method | pix2pix-style U-Net, settings enter every layer (FiLM) | CycleGAN |
| Output | ImageNet-ES-style photos **with the camera they were made for** (or auto-exposure style) | VizWiz-style photos, no settings |
| Training | 12 epochs, a snapshot every 4: pick the best epoch by its checks | 40k steps, identity loss weight 5 |
| Sets | `synthetic/gan_es_v2/gan_es_v2_pc150_p0/` (manual settings) and `_p1/` (auto-exposure) | `synthetic/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2/` |
| Model, index, checks | `<data root>/synthetic/gan_es_v2/` | `<data root>/synthetic/cyclegan_vizwiz_v1/` |

Each step is `uv run python -m generation.gan.<step> --config <config>`; `scripts/gan_pipeline.sh
<config>` runs them all in order (in tmux on the 5090; `sbatch scripts/slurm_gan.sh <config>` on Turing).
In the remote UI (`scripts/remote`), **Generation** (`n`; one list, the GANs first, then their diffusion versions)
starts, watches and stops runs and copies their sample grids and scores back (Results); **Start all four** starts
all four models at once, each in its own tmux session. Re-running skips what's done: a trained model, a check whose
result file is already in `model/` (training a new model deletes them), images on disk. Each config runs in its own
tmux session (`gan-<config>`), so several can train at the same time on the 5090; they share the GPU, so each is
slower than alone:

| Step | What it does |
|---|---|
| `index` | Image lists in `<run>/index/`. Test photos are kept out the same way as everywhere else: es-val photos es-test also has are dropped, and GAN 1 holds out the baselines index's tune scenes (`data.es_split: index`); VizWiz-Classification photos are removed by name and by dHash, as `generation.sources` does. |
| `check_pairs` | gan_es: a grid to check that photos line up with their originals, and which light folder is "on". |
| `train` | Trains the generator; checkpoint, sample grids and (with `snapshot_every`) generator snapshots `G_epochNN.pt` in `<run>/model/`, and `train_done.json` when it finishes. Refuses to overwrite a checkpoint without `--force`; a training stopped midway can't resume and restarts with `--force` (the pipeline script does this, and then remakes the images). |
| `evaluate` | gan_es: generated vs real photos of held-out scenes, per camera (brightness, noise, sharpness, L1; FID/KID with `torchmetrics[image]`). |
| `extra_checks` | gan_es: memorising (error on train vs held-out scenes), a "do nothing" baseline (the clean original vs the real photo: the GAN must beat it), and whether generated photos come out smoother than real ones. The pipeline runs it, and `evaluate`, on `last.pt` and on every snapshot. |
| `plot_settings` | gan_es: real vs generated brightness, noise and sharpness, one dot per camera setting and light (`model/settings_scatter.png`): dots on the diagonal = the setting comes out right. Drawn from `evaluate`'s table, for `last.pt` and every snapshot. |
| `generate` | `images/<wnid>/` + `metadata.jsonl` + `index_train.csv` (the team's format) for the config's sets, like a filtered FLUX run. gan_es images carry their camera (`mode`, `light`, `iso`, `shutter`, `aperture`). Resumable. Each set is part k of N images per class, in `<run>_pc<N>_p<k>/` (below). |
| `realism` | A small CNN tries to tell generated from real held-out photos; AUC ~0.5 = realistic. |

GAN 1 saves a snapshot every 4 epochs: run it with `--train-only` (remote UI: Generation → Train and check), compare
the snapshots' checks, then make the images from the best with `generate --checkpoint G_epochNN.pt --force`.
The clean originals are centre-cropped like the camera photos and passed through 64×64, so pairs line up and
match the Tiny ImageNet images used at generation.

Until 2026-11-30 the GANs made one 55-class set each in our label space (`classes: ours`); those sets and the MoE
configs that read them are gone (EXPERIMENT_CHOICES.md 3.13, 3.14). The MoE experiments are to be rebuilt.

**Class-balanced, disjoint sets, Genesis's way.** Both GANs make sets on **all 200 Tiny ImageNet classes**
(`generate.classes: tiny`, Tiny labels), 150 photos per class picked by Genesis's part rule (`generate.per_class`,
`generate.part`, or `--per-class N --part k`), into `<data root>/<output_dir>/<name>_pc<N>_p<k>/` (inside the model's
folder) with the run's own model
(trained once). GAN 1 makes parts 0 (manual settings) and 1 (auto-exposure) from its `sets:` list, GAN 2 part 2: the
same photos as the diffusion versions' sets and Genesis's own GAN sets, so all of them compare directly
(EXPERIMENT_CHOICES.md 3.11, 3.13). Quick check on CPU: `uv run pytest tests/test_gan.py tests/test_diffusion.py`.

**The GAN sets we use are Genesis's** (EXPERIMENT_CHOICES.md 3.16). His three folders (`synth_es_manual`,
`synth_es_auto`, `synth_vizwiz`) go in place of our parts 0, 1 and 2, in our layout, after a check that they are
the same photos and labels as our part rule picks; a set of ours already there is kept as `<set>_ours/`:

```bash
rsync -av -e 'ssh -p 8092' --exclude .DS_Store gan_images/ USER@HOST:diffusion/data/genesis_gan/   # from the Mac
uv run python -m generation.gan.import_sets --from genesis_gan                                    # on the 5090
```

`generate` then leaves those sets alone (`imported.json`), even with `--force`, so the pipeline (and Start all four)
runs realism and the label check on his images. To go back to ours, delete the set and rename its `_ours` copy.

### Diffusion versions of the GANs

To compare GAN vs diffusion with everything else fixed (Genesis's note "Diffusion versions of our GAN pipelines";
EXPERIMENT_CHOICES.md 11), each GAN has a diffusion twin that does the same job and runs through the same steps,
checks and pipeline (`generation/diffusion/`; Generation menu: **Diffusion · Camera**, **Diffusion · VizWiz LoRA**):

| | `configs/generate/diff_es.yaml` | `configs/generate/diff_vizwiz.yaml` |
|---|---|---|
| Twin of | GAN 1 (`gan_es`): the same ImageNet-ES pairs, preprocessing and condition | GAN 2 (CycleGAN): the same VizWiz pool |
| Method | Pixel-space U-Net (~74M, 128 px) from scratch: clean image concatenated to the noisy input, the 6 setting numbers added to the timestep embedding; DDIM sampling | LoRA on Stable Diffusion 1.5 learns the VizWiz look (no labels), then img2img on each upscaled Tiny photo with "a vizwiz-style photo of a {class}" |
| Sets | `synthetic/diff_es/diff_es_pc150_p0/` (manual settings) and `_p1/` (auto-exposure) | `synthetic/diff_vizwiz/diff_vizwiz_pc150_p2/` |

Both make **sets on all 200 Tiny ImageNet classes** (`generate.classes: tiny`): 150 train photos per class from the
baselines index, picked by Genesis's part rule, so parts 0, 1 and 2 are the same photos as his GAN sets
(`synth_es_manual`, `synth_es_auto`, `synth_vizwiz`). Each set has `images/`, `metadata.jsonl` and an
`index_train.csv` in the team's format. Needs the baselines index first (`uv run python -m baselines.index`): it
also gives both camera models (and `gan_es`, `data.es_split: index`) their 800 train / 200 tune scenes.

```bash
scripts/gan_pipeline.sh --train-only configs/generate/diff_vizwiz.yaml   # LoRA + model/strength_sweep.png
# look at the sweep, set generate.strength (0.3 / 0.45 / 0.6), then:
scripts/gan_pipeline.sh configs/generate/diff_vizwiz.yaml                # the set, realism, label check
scripts/gan_pipeline.sh configs/generate/diff_es.yaml                    # train, GAN 1's checks, both sets
uv run python -m generation.label_check --set <Genesis's set>/index_train.csv   # the same check for his sets
SETS=synthetic/diff_es/diff_es_pc150_p0,synthetic/diff_es/diff_es_pc150_p1,synthetic/diff_vizwiz/diff_vizwiz_pc150_p2
uv run python -m baselines.train --model resnet50 --mode clean --extra "$SETS" --extra-n 90000 --seed 0
```

`generation.label_check` (every Tiny-class set, run by the pipeline): does an ImageNet ResNet-50's top-5 still
contain the label, for the set and for the clean photos it was made from, plus a 50-image spot-check grid.
Compare classifier runs with the same command, model and seeds on Genesis's GAN sets (`--extra-root OLD=NEW`
if their CSV paths are from another machine), on no extras, and on the 90k clean-copies control. Sampling is
slower than a GAN: expect the camera model's checks to take roughly 20 minutes per checkpoint on the 5090.

## Training and evaluating models

```bash
uv run python -m camawaremoe.train --config configs/experiments/r50_asis.yaml   # ResNet-50 as-is
uv run python -m camawaremoe.eval.report                                       # compare everything
```

To run **every** experiment in one go: `uv run python -m camawaremoe.train.run_all`. It first checks
that each experiment's data is there (`--check` does only that) and stops if any is missing, saying
how to get it (`--skip-missing` runs just the ready ones). It then trains and scores each experiment
in turn, as-is baselines first, and writes `results/summary.csv`. Re-running resumes. On the remote,
use **Experiments** (`p`) in the remote UI: it runs the batch in tmux (`scripts/remote_experiments.sh`)
and **Report only** copies the report back to your Mac.

For now `configs/experiments/` holds only the as-is baselines (`r50_asis`, `r152_asis`,
`mobilenet_asis`): the FLUX img2img experiments were removed (`EXPERIMENT_CHOICES.md` 3.17) and the
MoE experiments run in `baselines/` (EXPERIMENT_CHOICES.md 13). The experiment table's baselines run from `baselines/` instead
(below). `kind: mix` data configs stack datasets; ImageNet-ES photos are never damaged. Trained alone on ImageNet-ES (55 of our classes), the loss
covers only those classes (`loss_classes: covered`).

An experiment combines a model, training data and a recipe by name (`configs/experiments/`). Runs
go to `<data root>/runs/<experiment>/seed<k>/` and resume if stopped. Every model is scored by the
same evaluation: top-1/top-5 (any of an image's labels counts), per quality flag on
VizWiz-Classification, per camera setting on ImageNet-ES. **Adding a model: see CONTRIBUTING.md.**

## Baselines on the Tiny ImageNet classes

`baselines/` holds plain classifiers (no experts, no settings) that, unlike everything above, predict the
**200 Tiny ImageNet classes** (ImageNet-ES uses the same ones) and score VizWiz on the 55 classes the two
share, so their numbers aren't comparable with `results/summary.csv` (EXPERIMENT_CHOICES.md 2.4, 10).
Results so far: `results/mobilenet_baselines/README_results.md`.

```bash
uv run python -m baselines.index                       # the fixed splits, once (needs ImageNet-ES and Tiny ImageNet)
scripts/baselines_plan.sh                              # the experiment table, all but the MoE rows (resumable)
JOBS=1 scripts/baselines_plan.sh                       # one run at a time (default: up to 4, packed by model)
OPTIONAL=1 ONLY=3a scripts/baselines_plan.sh           # the optional rows 10 and 13 too; only row 3a's steps
uv run python -m baselines.progress --watch            # a bar per run and the ETA (shown above the plan in tmux)
uv run python -m baselines.train --mode mixed --seed 0 # one run: MobileNetV3 on Tiny + real ES photos (manual + auto)
uv run python -m baselines.test --checkpoint <run>/best.pt    # ES-test auto + VizWiz (55 classes)
uv run python -m baselines.test --checkpoint <run>/best.pt --tests vizwiz_200 --tag vizwiz200   # VizWiz, all 200 classes
scripts/vizwiz_200.sh                                  # that for every finished run, then the table
uv run python -m baselines.collect                     # one table over every run
sbatch scripts/slurm_cls.sh --extra synthetic/gan_es_v2,synthetic/cyclegan_vizwiz_v1 --extra-n 90000
uv run python -m baselines.wise_ft --ckpt <run>/best.pt       # blend with the pretrained weights
uv run python -m baselines.train --experiment 2d --model moe --mode mixed --seed 0   # the MoE (EXPERIMENT_CHOICES.md 13)
uv run python -m baselines.pick_best                   # rows 8 / 9: the best of 2d / 3d / 4d, and why
```

The plan runs the experiment table (EXPERIMENT_CHOICES.md 12): rows 1 (pretrained ResNet-50 / ResNet-152 /
MobileNetV3), 2-7 (real data, + GAN set, + diffusion set, the hand-damage control, + geometric damage on the
synthetic sets), 11-12 (AugMix), each with 3 seeds; then rows 14-16, 19, 20 (clean mode: no damage on Tiny; seed 0
only); with `OPTIONAL=1` also rows 10, 13 and 17-18; in run folders `exp<row>_<model>_s<seed>`. ResNet-152 runs go
after every other run. The rows are in `configs/baselines/experiments.yaml` (each question, its runs, and what they train on, down to
which generator and what it was trained on; `python -m baselines.table` prints them). A row whose GAN
or diffusion sets aren't finished waits (listed at the end, not a failure). In tmux, a progress board sits above the
plan's output: a bar per run (done with its ES-test auto score, running with its epoch and time left, queued,
waiting for sets, failed) and the ETA for the whole table. Up to `JOBS` (default 4) runs share the GPU, within the
table's `gpu:` rules: one ResNet-152 at a time and never next to a ResNet-50, up to 2 ResNet-50s, up to 4
MobileNets; a run that still runs out of GPU memory is retried once with nothing else running.

The MoE (EXPERIMENT_CHOICES.md 13: a shared ResNet-50 trunk, 4 experts, a router that blends the top 2 and reads camera
settings in training only) runs in the same plan: 2d / 3d / 4d / 5d on rows 2-5's data (3 seeds), 14d-16d and 20d on rows 14-16's and 20's
(seed 0), two at a time on the GPU and never next to a ResNet-152. The presentation set (the table's `first:`:
2d / 3d / 4d / 5d, then 8 and 9a seed 0; EXPERIMENT_CHOICES.md 13.10) runs before every other run, marked `*` on the board. Its ablations, 8 (fixed equal gates) and 9a-c (no
settings / settings dropout without KL / + hand flaw labels), are wave 3. Once every seed of 2d / 3d / 4d is done,
`baselines.pick_best` picks the best of them by mean ES-tune auto, writes which and why to
`runs/baselines/moe_pick.json` (and `moe_pick.md`, for the pick log in EXPERIMENT_CHOICES.md 13.8; **Results** in the
remote UI copies both to the Mac with the table, into `~/Desktop/results_<yyyy>_<mm>_<dd>`), and the ablations train on that data. MoEs whose router reads settings also score ES-test manual with the real settings
(`test_summary_manual_settings.json`): an upper bound, never a result.

In the remote UI: **Experiments** (`p`) → **Tiny ImageNet baselines** builds the index, runs the plan in tmux (`scripts/remote_baselines.sh`) and
copies the table back. **Experiments** → **MoE benchmarks** explains where the MoE rows run (in that plan).

| Module | What it does |
|---|---|
| `index` | `<data root>/baselines/index/`: Tiny ImageNet 450 train / 50 tune per class; ImageNet-ES es-val 4 train / 1 tune scene per class, es-test test; `vizwiz_test.csv`. The team's splits, minus es-val photos of scenes es-test also has. `--es-root imagenet_es_256` for the 256 px copies. |
| `train` | MobileNetV3, ResNet-50, ResNet-152 or the MoE (`--model`; `--moe-gates/--moe-settings/--moe-flaw-labels` for its ablations) on Tiny ImageNet with hand-coded damage (`--mode clean/flaws/camera/mixed/geometric`, or AugMix: `augmix`, `augmix+mixed`) plus real ES photos in every batch (manual and auto; `--es-captures manual` for manual only); best epoch by ES-tune auto. `--experiment 3a` names the run after its table row. |
| `test` | `--pretrained-only --model resnet50` for an untouched model (row 1). ES-test auto (10,000), VizWiz (2,397, guesses limited to the 55 shared classes, right if any label), `vizwiz_200` (the same photos, guesses from all 200 classes), ES-test manual and ES-tune on request; per light, setting and quality flag. |
| `moe`, `pick_best` | The MoE (model, losses, routing statistics); the pick of rows 8 / 9's data. |
| `collect` | `baseline_results.md/.csv`: mean ± std over seeds, one row per experiment-table row (then per model, data, mode and extra set for runs outside the table). |
| `classifier`, `wise_ft` | ResNet-50 / MobileNet on real data plus synthetic sets, tested on ES-test, clean Tiny and VizWiz; WiSE-FT blends it with the ImageNet weights at several alphas. |
| `calibrate` | Fits the camera simulation to real ES photos (`configs/baselines/camera_model.json`); needs `uv sync --extra calibrate`. |
| `export`, `preview` | Save the damaged Tiny images as `synthetic/systematic_<mode>/` sets; a picture of every flaw. |

`--extra` (train and classifier) takes index-format CSVs or synthetic run folders such as a GAN part
(`synthetic/gan_es_v2/gan_es_v2_pc150_p0`): labels are mapped to Tiny classes, and images made from held-out Tiny images
are left out. Runs go to `<data root>/runs/baselines/`. Lighter downloads, if you don't need the full sets:
`scripts/download_imagenet_es_256.py` (256 px copies) and `scripts/download_vizwiz_cls.py` (only the
VizWiz-Classification photos with a Tiny class), after `uv sync --extra downloads`. Quick check on CPU:
`uv run pytest tests/test_baselines.py`.

## Working as a team

See CONTRIBUTING.md for adding models and the full rules. In short:


- Work on branches and merge to `main` through pull requests. Keep `main` working.
- `uv run pytest` and `uv run ruff check .` should pass before merging.
- Dependencies change only through `uv add` + a committed `uv.lock`, so everyone stays in sync.
- Never edit a config after a run used it, and never overwrite a dataset version: add new ones.
- On the shared GPU machine, use your own Linux account and clone, and check `nvidia-smi`
  (or use a job queue) before launching GPU jobs.
