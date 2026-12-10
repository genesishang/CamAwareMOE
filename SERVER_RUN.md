# Server run: versions 2 and 3 of the hand-coded flaws (rows 21-22) and the realism checks

Everything below runs on the server (Linux, RTX 5090) from the repo root, with `uv run`. The laptop work (choosing
the flaws on the VizWiz val split, the one frozen test measurement) is already done; nothing here changes the flaws.

Version 4 (framing, rotation and obscured refitted by CLIP; objects pasted into real VizWiz scenes) was tried and
kept nothing: on the val split the refits lost to version 3 on all three flaws, and the scene step, though closer to
real photos, dropped ResNet-50 top-5 on the pasted objects from 62% to under 10%. So the final set is version 3
(`configs/baselines/flaw_model.json` = `flaw_model_v3.json`), row 22. There is no row 23.

## 0. Get the code

```bash
git fetch origin && git checkout flaw-check && git pull       # once the branch is pushed
# or, from the laptop:  scripts/sync_to_remote.sh <user> <host>
uv sync --extra calibrate                                      # pytorch-fid; open-clip-torch for set_check
```

The flaw checks need the VizWiz split file. Make it once on the server (it needs every VizWiz-Classification photo for
the near-duplicate check) or copy the laptop's:

```bash
uv run python scripts/download_vizwiz_cls.py --all && uv run python -m baselines.flaw_split
# or: scp -P 8092 data/baselines/index/vizwiz_flaw_split.csv <user>@<host>:diffusion/data/baselines/index/
```

The scene step is off (`p_scene = 0`), so the background bank (`baselines.scene --make`) is not needed.

## 1. Export the hand-damaged sets (CPU, about the same time as row 5's export)

```bash
uv run python -m baselines.export --modes mixed --tag v3 --flaw-version 3     # synthetic/systematic_v3_mixed
uv run python -m baselines.export --modes mixed --tag v2 --flaw-version 2     # only if systematic_v2_mixed isn't there
```

Each writes 90,000 train + 10,000 tune images (`index_train.csv`, `index_tune.csv`) and records its flaw model in
`flaw_model.json`; resuming a set made with other flaws is refused. Check:

```bash
for v in v3; do uv run python - "$v" <<'EOF'
import sys, pandas as pd
from camawaremoe.utils.paths import resolve_data_path
d = resolve_data_path(f"synthetic/systematic_{sys.argv[1]}_mixed")
for role in ("train", "tune"):
    df = pd.read_csv(d / f"index_{role}.csv")
    print(sys.argv[1], role, len(df), "stacked:", int(df.flaw.str.contains("+", regex=False).sum()),
          dict(df.flaw.value_counts().head(8)))
EOF
done
```

## 2. Train and evaluate rows 21 and 22 (ResNet-50, ResNet-152, MobileNetV3, MoE; 3 seeds)

The plan trains each run, then tests it on ES-test auto + VizWiz (55 classes, per quality flag), then ES-test manual.

```bash
for r in _21 _22; do ONLY=$r nohup scripts/baselines_plan.sh >> baselines_plan_21_22.log 2>&1; done &
uv run python -m baselines.progress --watch                    # progress
```

### VizWiz with all 200 outputs (the model may pick any Tiny class; a guess outside the 55 is wrong)

```bash
RUNS=$(uv run python -c 'from baselines.common import runs_dir; print(runs_dir())')
for d in "$RUNS"/exp2[0-3]*_s[0-2]; do
  [ -f "$d/best.pt" ] && [ ! -f "$d/test_summary_vizwiz200.json" ] &&
    uv run python -m baselines.test --checkpoint "$d/best.pt" --tests vizwiz_200 --tag vizwiz200
done
```

### The table, and VizWiz by flaw group, both ways

```bash
uv run python -m baselines.collect     # the table, then "VizWiz accuracy per flaw" (55 and 200 classes):
                                       # each flaw's accuracy, its change from clean photos, the one that hurts most
```

## 3. How real does each extra set look? (`baselines.set_check`)

Every extra set, on the VizWiz val split (choosing; never fitted on), 1,000 images each:

```bash
S=synthetic
uv run python -m baselines.set_check --n 1000 --sets \
  hand_v1=$S/systematic_mixed/index_train.csv hand_v2=$S/systematic_v2_mixed/index_train.csv \
  hand_v3=$S/systematic_v3_mixed/index_train.csv \
  gan_es_p0=$S/gan_es_v2/gan_es_v2_pc150_p0/index_train.csv gan_es_p1=$S/gan_es_v2/gan_es_v2_pc150_p1/index_train.csv \
  cyclegan_vizwiz_p2=$S/cyclegan_vizwiz_v1/cyclegan_vizwiz_v1_pc150_p2/index_train.csv \
  diff_es_p0=$S/diff_es/diff_es_pc150_p0/index_train.csv diff_es_p1=$S/diff_es/diff_es_pc150_p1/index_train.csv \
  diff_vizwiz_p2=$S/diff_vizwiz/diff_vizwiz_pc150_p2/index_train.csv
```

The sets that imitate ImageNet-ES (GAN 1, the diffusion U-Net, the camera part of ours), against the ES tune scenes:

```bash
uv run python -m baselines.set_check --ref es --n 1000 --sets \
  gan_es_p0=$S/gan_es_v2/gan_es_v2_pc150_p0/index_train.csv gan_es_p1=$S/gan_es_v2/gan_es_v2_pc150_p1/index_train.csv \
  diff_es_p0=$S/diff_es/diff_es_pc150_p0/index_train.csv diff_es_p1=$S/diff_es/diff_es_pc150_p1/index_train.csv \
  hand_v3=$S/systematic_v3_mixed/index_train.csv
```

Results: `<data root>/runs/baselines/set_check/set_check_<ref>_<split>_64.md` (one table across sets, per flaw where a
set has flaw labels; for `--ref es` its "camera" images too) and a folder per set.

### Once everything is frozen: the one test measurement

Only after every set and choice above is final, once, with the same arguments plus `--split test --final` (logged to
`<data root>/runs/baselines/test_access.log`):

```bash
uv run python -m baselines.set_check --split test --final --n 1000 --sets <the same list as on val>
```

Don't rerun it to compare or choose anything; `--ref es` has no test variant (the ES test scenes stay for accuracy).

## 4. Realism and usefulness of every set, in one folder for the report (`baselines.realism_report`)

On `main` (`git checkout main && git pull --ff-only && uv sync --extra calibrate`), after rows 14-16 and 19-22 are
collected (`uv run python -m baselines.collect`, so `baseline_results.csv` has their accuracy; without it the accuracy
columns are n/a and everything else is still measured).

The discriminator AUC uses the two trained GAN discriminators as fixed judges. Their checkpoints must be at (the paths
`generation.gan.common.checkpoint` gives for the two configs; `scripts/gan_pipeline.sh` already leaves them there if
the GANs were trained on this server):

| Checkpoint | Config | Holds | Judges |
|---|---|---|---|
| `<data root>/synthetic/cyclegan_vizwiz_v1/model/last.pt` | `configs/generate/cyclegan_vizwiz.yaml` | `D_B` (CycleGAN) | every set, vs VizWiz val and ES |
| `<data root>/synthetic/gan_es_v2/model/last.pt` | `configs/generate/gan_es_v2.yaml` | `D` (GAN 1) | camera-style sets (gan_es_*, diff_es_*), vs ES only |

`<data root>` is `$CAMAWAREMOE_DATA_ROOT` (default `<repo>/data`). If they were trained elsewhere, copy them in, e.g.
from the laptop: `scp -P 8092 <local data>/synthetic/cyclegan_vizwiz_v1/model/last.pt
<user>@<host>:diffusion/data/synthetic/cyclegan_vizwiz_v1/model/` (and the same for `gan_es_v2`). Check:

```bash
D=$(uv run python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
ls -l "$D/synthetic/cyclegan_vizwiz_v1/model/last.pt" "$D/synthetic/gan_es_v2/model/last.pt"
```

A missing checkpoint doesn't stop the run: that column says `n/a (no checkpoint at ...)`. Then:

```bash
nohup uv run python -m baselines.realism_report --workers 16 > realism_report.log 2>&1 &
```

Every default set that exists (clean_tiny, hand_v1-v3, gan_es_p0/p1, cyclegan_vizwiz_p2, diff_es_p0/p1, diff_vizwiz_p2),
all their images, against VizWiz val and the measured half of the ES tune scenes (never a test photo, nothing fitted on
them). report.md's main table, per set: FID, precision, recall, discriminator AUC (D_B), discriminator AUC (GAN 1,
camera-style sets only), each AUC also as its distance from 0.5. metrics.csv also has KID, CLIP-KID, gap closed, object
kept (pretrained ResNet-50) and brightness / sharpness; report.md also has realism vs accuracy and the per-flaw tables of
the hand-coded sets. The CycleGAN was trained to fool D_B (and GAN 1 to fool its D), so their own sets' AUCs are
optimistic. Everything goes to `<data root>/runs/baselines/realism_report/` (metrics.csv, metrics.json, report.md,
README.md, figures/; features/ caches the features, so a rerun only measures). `--n 200` for a quick check;
`--sets name=<index_train.csv>` for other sets.

Before measuring anything it checks every set's images and both references and stops with a list of what is missing.
To measure what is there and skip the rest (README.md lists the skipped ones):

```bash
nohup uv run python -m baselines.realism_report --workers 16 --skip-missing > realism_report.log 2>&1 &
```
