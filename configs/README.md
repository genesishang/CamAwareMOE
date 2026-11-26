# Configs

YAML files describing *what* to run. No code here. Pass one with `--config`.

| Folder | Contents |
|---|---|
| `generate/` | Synthetic image generation (`schnell.yaml` = default, `dev.yaml` = slower, higher quality) |
| `data/` | Dataset definitions: name, version, location under the data root, class mapping |
| `model/` | Architectures: plain ResNet-50 baseline, MoE (experts, router) |
| `experiments/` | One file per training run: which data + model + training settings |

Conventions:
- Paths to data are relative to `$CAMAWAREMOE_DATA_ROOT` (default `<repo>/data`).
- Never edit a config after a run has used it. Copy it to a new name instead, so every
  result stays traceable to the exact settings that produced it.
- Datasets are versioned by folder name (`synthetic/schnell_v1`). A regenerated or
  re-filtered dataset gets a new version, never overwrites the old one.
