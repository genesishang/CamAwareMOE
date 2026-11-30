# Contributing

How to add a model, a generation option or an experiment, and the rules that keep everyone's
results comparable. Why the existing experiments are set up as they are: `EXPERIMENT_CHOICES.md`.

## Add a model in 3 steps

Every model trains on the same data and is scored by the same code, so results compare fairly.
A new model only needs to say what it is and what it needs.

**1. A model config**: `configs/model/<name>.yaml`. For any torchvision model this is all the code
it takes:

```yaml
name: efficientnet_b0          # torchvision model name, or a @register-ed builder (step 2)
pretrained: IMAGENET1K_V1      # torchvision weights; null = random init
head: imagenet_rows            # 200-class head from the ImageNet rows of our classes
input_size: 224
resize: 256
normalize: imagenet
batch_size: 256                # what fits on the 5090 (32 GB)
optimizer:
  name: sgd                    # sgd or adamw
  lr: 0.01                     # head learning rate
  backbone_lr_scale: 0.1       # the rest trains at lr * this
  momentum: 0.9
  weight_decay: 1.0e-4         # floats need a dot: YAML reads 1e-4 as text
```

**2. Only for a model torchvision doesn't have**: a builder in `src/camawaremoe/models/<name>.py`,
imported in `models/__init__.py`. It returns a module whose output is logits over our 200 classes
(`camawaremoe.classes` order); `models/heads.py` has `swap_head()` for ImageNet-style models.

```python
from .registry import register

@register("my_model")
def build(cfg):
    model = ...
    model.head_name = "fc"   # optional: lets the head train at the full learning rate
    return model
```

**3. An experiment**: `configs/experiments/<name>.yaml`, pointing at the pieces:

```yaml
# EfficientNet-B0 fine-tuned on the img2img images
model: efficientnet_b0          # configs/model/
data: synth_i2i_v1              # configs/data/: training data (its test split is scored too)
train: finetune_short           # configs/train/: epochs, warmup, label smoothing
eval: [vizwiz_cls, imagenet_es_test]
seeds: [0, 1, 2]
```

To try another setting (say a lower learning rate), copy the model config to a new name, change
it there, and point a new experiment at it.

Run it, then compare with everyone's results:

```bash
uv run python -m camawaremoe.train --config configs/experiments/<name>.yaml
uv run python -m camawaremoe.eval.report      # -> results/summary.csv
```

`train: none` evaluates the model as it comes, with no training (the as-is baselines). Running
the same command again resumes a stopped run and skips finished ones; `--force` starts over. A
quick check that it all runs: add `--limit-batches 2 --seeds 0`. Quick runs go to
`<data root>/runs_quick/`, never `runs/`, so they can't pass for real results. A run folder made
with different settings is refused rather than resumed: use a new experiment name, or `--force`.

## Add a generation option

New synthetic images (another prompt style, strength, image size, step count, model)
become a new dataset next to the existing ones, never a change to one.

**1. A generation config**: copy one in `configs/generate/` to a new name and change it there.
Give it a **new `output_dir`** (e.g. `synthetic/schnell_i2i_v2`), so it can't overwrite an existing
dataset. `schnell_i2i.yaml` explains each field.

**2. Only for a new prompt style**: add a builder in `generation/prompts.py`, register it as a new
version N in `PROMPT_BUILDERS` (1 and 2 are retired: don't reuse them), and set `prompt_version: N`. Don't change an existing version: every manifest
built with it would change (`manifest` refuses to overwrite a different one).

**3. Only for a different diffusion model or mode** (not FLUX img2img): that needs
code in `generation/generate.py`. Talk to the team first; it's the one part that isn't config.
The diffusion versions of Genesis's GANs are the exception: `configs/generate/diff_es.yaml` and
`diff_vizwiz.yaml` run with `generation.gan` (`scripts/gan_pipeline.sh <config>`, see the README), and a new
setting is again a copied config with a new `output_dir`. The GANs themselves are Genesis's; we don't train our own.

**4. Pilot, then the full run**, from the remote UI (`./scripts/remote`):

| Key | Step |
|---|---|
| `s` | Settings: set the generation config to yours (Manifest, Sample run, Full run, Status, Filter and Download all use it, so set it back afterwards) |
| `r` | Sample run: a few images per pilot class and a contact sheet. Look at it before going on |
| `f` | Full run: the whole dataset in tmux (~12 h for 115k images) |
| `l` | Filter → apply: keeps the best images per class, moves the rest to `rejected/` |

Or by hand: `python -m generation.{sources,manifest,generate,filter} --config <yours>`.

**Classes left short by the filter?** Top it up in place, before any experiment trains on it:
`python -m generation.topup --config <yours> --target 300 --dry-run` shows how many images that
takes, without `--dry-run` it runs (remote UI: Filter → Top up). It reads `counts.csv`, generates
for the short classes only, keeps what passes the same CLIP check and deletes the rest.

**5. A data config** so experiments can train on it: `configs/data/<name>.yaml`.

```yaml
kind: synthetic
runs: [synthetic/schnell_i2i_v2]   # one or more filtered runs
val_frac: 0.05
test_frac: 0.05
breakdowns: [origin, source_flaws]
```

To train on it together with other data, stack them with a mix:

```yaml
kind: mix
parts: [synth_i2i_v2, es_val_train]   # data configs, by name
breakdowns: [origin]
```

## Add an experiment

**1. An experiment file**: `configs/experiments/<name>.yaml` (see step 3 of adding a model). It
names a model, training data, a training recipe and the test sets. Always score on
`[vizwiz_cls, imagenet_es_test]` so it compares with everything else.

**2. Only if you need different settings**, copy the piece to a new name and change the copy:

| Folder | What it sets |
|---|---|
| `configs/model/` | architecture, weights, batch size, optimizer |
| `configs/train/` | epochs, warmup, label smoothing; optional `camera_sim:` and `corruptions:` to damage training images |
| `configs/sim/` | camera simulator: exposure, motion blur, noise, JPEG (DRK, BRT, BLR) |
| `configs/corrupt/` | corruptions: framing, finger occlusion, rotation (FRM, OBS, ROT) |
| `configs/data/` | training data (above); `loss_classes: covered` for data that has only some of our classes |

Preview damage before training on it: `python -m camawaremoe.data.camera_sim --preview photo.jpg
--sim <name>` and `python -m camawaremoe.data.corruptions --preview photo.jpg --corrupt <name>`.

**3. Run it**: one experiment with `python -m camawaremoe.train --config <file>`, or every
experiment with `python -m camawaremoe.train.run_all` (remote UI: **Experiments**, `p`). The batch
skips finished runs, so it only trains what's new. Use `--experiments <name> ...` (or **Run what's
ready** in the UI) so a teammate's experiment that is still missing data doesn't block yours.

**4. Write down why**: add a section to `EXPERIMENT_CHOICES.md` saying what the experiment tests,
what it's compared against, and what you rejected. Add it to the table in section 7.

**5. Share the results**: **Experiments → Report only** (or `python -m camawaremoe.eval.report`)
rewrites `results/summary.csv` from every run; commit it.

## What's shared (don't change it per model)

- **Data**: `configs/data/` + `camawaremoe.data.datasets`. Splits are fixed by hashing, labels are
  always our 200 classes.
- **Evaluation**: `camawaremoe.eval.evaluate`. Top-1 counts a prediction if it is any of an image's
  labels. Breakdowns per quality flag (VizWiz-Classification) and camera setting (ImageNet-ES).
- **Outputs**: each run writes `<data root>/runs/<experiment>/seed<k>/` with `config.yaml` (the
  experiment as run), `train_log.jsonl`, `best.pt`, `last.pt` and `metrics/<dataset>.json` (with
  the git commit it ran from).
- **Test sets**: VizWiz-Classification and ImageNet-ES es-test are for final evaluation only.
  Choose checkpoints and settings on synthetic val, never on them.
- **The exception: `baselines/`.** The Tiny ImageNet baselines have their own labels (Tiny ImageNet's 200
  classes), splits (`python -m baselines.index`), evaluation and table (`python -m baselines.collect`), so
  their numbers never go next to `results/summary.csv`. The same test-set rule holds there: checkpoints are
  picked on ES-tune, never on ES-test or VizWiz.

## Rules

- Work on a branch and merge to `main` through a pull request. Keep `main` working.
- `uv run pytest` and `uv run ruff check .` pass before merging. New code comes with a
  CPU test on tiny fake data (see `tests/conftest.py`: `fake_data`).
- Never edit a config after a run used it: copy it to a new name. Results stay traceable. The same
  goes for datasets: a new generation run gets a new `output_dir`.
- `results/summary.csv` is generated: on a merge conflict, don't merge it by hand. Take either
  side, then regenerate it (`python -m camawaremoe.eval.report` or Experiments → Report only).
- Dependencies change only through `uv add` + the committed `uv.lock`.
- The 5090 runs one big job at a time. Say in the team chat before starting a run, and check
  `nvidia-smi` first. Run long jobs in tmux so they survive a dropped connection.
