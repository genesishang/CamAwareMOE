# Configs

YAML files describing *what* to run. No code here. Pass one with `--config`.

| Folder | Contents |
|---|---|
| `generate/` | Synthetic image generation: `schnell_i2i.yaml` = FLUX img2img from real VizWiz photos (`generation.generate`, the default); `diff_es.yaml` and `diff_vizwiz.yaml` are the diffusion versions of Genesis's two GANs (`generation.diffusion`, run by the `generation.gan` steps). The GANs themselves are Genesis's; this repo doesn't train its own |
| `data/` | Datasets for training and evaluation: `kind` (synthetic, vizwiz_cls, imagenet_es, or mix to stack several by name), location under the data root, `breakdowns` to report; `loss_classes: covered` limits the training loss to the classes the data has |
| `model/` | One file per model: architecture, pretrained weights, input size, batch size, optimizer |
| `sim/` | Camera simulator settings: phone exposure limits, shake, noise and JPEG strengths. `phone_v2.yaml` = `phone_v1` + overexposed shots (used by `finetune_degraded`) |
| `corrupt/` | Corruptions (`vizwiz_v1.yaml`): framing, finger occlusion and rotation probabilities and strengths |
| `train/` | Training recipes: epochs, warmup, label smoothing (`none` = evaluate only); optional `corruptions:` and `camera_sim:` by name to degrade training images |
| `experiments/` | One file per experiment: `model` + `data` + `train` by name, `eval` datasets, `seeds` |
| `baselines/` | `camera_model.json`: the camera simulation of the Tiny ImageNet baselines (`baselines.augment`), fitted to real ES photos by `python -m baselines.calibrate`. Not YAML: the baselines take command-line options |

An experiment names its pieces; `camawaremoe.utils.config.load_experiment` loads them and each run
saves the result next to its outputs. See CONTRIBUTING.md for adding a model.

Conventions:
- Paths to data are relative to `$CAMAWAREMOE_DATA_ROOT` (default `<repo>/data`).
- Never edit a config after a run has used it. Copy it to a new name instead, so every
  result stays traceable to the exact settings that produced it.
- Datasets are versioned by folder name (`synthetic/schnell_i2i_v1`). A regenerated or
  re-filtered dataset gets a new version, never overwrites the old one.
