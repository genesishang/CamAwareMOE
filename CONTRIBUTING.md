# Contributing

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
quick check that it all runs: add `--limit-batches 2 --seeds 0 --runs runs_scratch`.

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

## Rules

- Work on a branch and merge to `main` through a pull request. Keep `main` working.
- `uv run pytest` and `uv run ruff check src tests` pass before merging. New code comes with a
  CPU test on tiny fake data (see `tests/conftest.py`: `fake_data`).
- Never edit a config after a run used it: copy it to a new name. Results stay traceable.
- Dependencies change only through `uv add` + the committed `uv.lock`.
- The 5090 runs one big job at a time. Say in the team chat before starting a run, and check
  `nvidia-smi` first. Run long jobs in tmux so they survive a dropped connection.
