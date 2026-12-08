# Remote terminal UI

A terminal UI for running the image-generation pipeline on the remote GPU machine from your
laptop: connect, copy the code, set up Python, run a sample, start the full run, watch it.

```bash
scripts/remote            # from the repo root (installs packages on first run; needs Node 22+)
```

On first launch it asks for your user, host, port and remote folder, and saves them in
`.camaware-remote.json` at the repo root (git-ignored, so each teammate has their own).

## Usual order

| Key | Action | What it does |
|---|---|---|
| `c` | Connection | Not connected: opens one shared SSH connection (password once per session; stays open 8 h idle), then checks the machine. Connected: **Check machine** (GPU, memory in use, driver CUDA version (needs 13.2+), disk, uv, tmux, project, full run and dataset downloads) or **Disconnect** (running jobs keep going) |
| `y` | Sync code | Shows what changed, asks, then copies the code with rsync (never data or `.venv`; never deletes). Then sets up the Python environment when needed: `uv sync` when `pyproject.toml` or `uv.lock` changed, or a new `.venv` the first time (asks first while a job is running, since packages would change under it) |
| `e` | Setup env | On demand: uv-managed Python 3.12 + `uv sync`, then checks PyTorch sees the GPU (Sync code does this when needed). "Rebuild" fixes `Python.h` errors |
| `w` | Datasets | Pick a dataset, then what to do: **VizWiz** (~19 GB: everything, only val and test, or check what's there) **ImageNet-ES** (es-val + es-test, 26 GB zip, ~54 GB at peak) or **Tiny ImageNet** (train + val, 248 MB). Each downloads in its own tmux session (`vizwiz`, `imagenet-es`, `tiny-imagenet`); resumable; press again to re-attach to a running download or restart an ended one |
| `r` | Sample run | N pilot images with a live progress bar, then copies the contact sheet to `outputs/remote/` and opens it |
| `f` | Full run | Starts the 115k-image run in tmux session `gen` on the remote; it survives quitting the UI or losing Wi-Fi |
| `t` | Status | Live progress bar, img/h, ETA, peak VRAM, GPU use, last log lines (refreshes every 5 s; `p` = pilot) |
| `a` | Attach | Lists every open window on the remote (FLUX run, each GAN run, experiments, the baselines plan, downloads), marked running or finished, and opens the one you pick. Detach with ← (or Ctrl+b then d) to come back to the list; ← or Esc there goes back (Ctrl+c in a window stops that job) |
| `l` | Filter | CLIP filter: report pass rates, or apply (keep best 500/class, move the rest to `rejected/`). **Top up**: asks for a target per class, shows the plan, then generates more for classes below it in tmux `gen`, adds those that pass CLIP to the run and deletes the rest |
| `n` | Generation | Training images from Tiny ImageNet (`generation.gan`), all made Genesis's way (all 200 classes, 150 per class, parts 0/1/2). One list, GANs first: **GAN · GAN 1: ImageNet-ES style** (`gan_es_v2.yaml`: keeps each photo's camera settings, a snapshot every 4 epochs; makes the manual and auto sets), **GAN · GAN 2: VizWiz style** (`cyclegan_vizwiz.yaml`), then their diffusion twins **Diffusion · Camera** (`diff_es.yaml`: trains once, then makes the manual and auto sets) and **Diffusion · VizWiz LoRA** (`diff_vizwiz.yaml`: Train and check also draws `model/strength_sweep.png`, which Results copies back, to pick the img2img strength), or another config. **Start all four** starts all four models at once, each in its own tmux session, after one confirmation (one already running is left alone; it doesn't attach: use **Attach** (`a`)). **Run all steps** (index, train, evaluate, generate, realism check) runs `scripts/remote_gan.sh` in that model's own tmux session (`gan-<config>`, e.g. `gan-gan_es_v2`), so **different models can run at the same time** (they share the GPU; with fewer than 16 CPU cores it warns that image loading will compete too). The same model can't run twice; resumable (a trained model isn't retrained, a check whose result file is in `model/` isn't rerun, images on disk are kept; a training stopped midway starts over). **Train and check** stops before making images (`--train-only`), to inspect the checks first. **Retrain from scratch** replaces the model and its images. **Attach** / **Stop** as for Experiments; with several GAN/diffusion windows open they ask which, and Stop ends only that one. **Results** copies the run's sample grids and scores (`model/`, not checkpoints) into your local data folder, prints the realism AUC and each checkpoint's extra checks (held-out error vs the do-nothing baseline, memorising), and opens the latest sample grid |
| `p` | Experiments | **Check data** (which experiments are ready, how to get missing data), **Run all** (asks: **All experiments**, or **Baselines only**: the one-seed as-is experiments `r50_asis`, `r152_asis`, `mobilenet_asis`, via `run_all --one-seed`, whose data check covers only them; minutes) / **Run what's ready** (checks the data, then trains and scores every experiment in tmux session `exp` and writes `results/summary.csv`; resumable; a day or more), **Stop** while running (watch the batch with Attach, `a`), **Report only** (rebuilds the report and copies `results/summary.csv` to your Mac), **Tiny ImageNet baselines** (what the Baselines menu was: the experiment table's rows 1-7 and 10-13 in `baselines/`: **Build index** (`python -m baselines.index`, once after the downloads; picks the full or 256 px ImageNet-ES copy), **Run the plan** (`scripts/baselines_plan.sh` in tmux session `baselines`: everything, everything + the optional rows 10 and 13, train + test only, or the ES-test manual tests only; then **Packed by model** (up to 2-4 runs at once by the remote's CPU cores: one ResNet-152 at a time and never next to a ResNet-50, up to 2 ResNet-50s, up to 4 MobileNets) or **One at a time** (recommended while another GPU job runs); resumable; warns about other GPU jobs), **Progress** (the board once: a bar per run and the ETA; Attach shows it live above the plan), **Stop**, **Results** (rebuilds the table on the remote, copies it, with the MoE pick and every MoE run's Grad-CAM (`exp*_moe_s*/gradcam/`), to `~/Desktop/results_<yyyy>_<mm>_<dd>` (one folder per day), shows it and lists failed steps)), **MoE benchmarks** (coming soon: the table's MoE rows 2d, 3d, 4d, 8, 9; runs nothing yet) |
| `g` | Download | Copies results to your Mac: reports, **any synthetic set** (every FLUX and GAN run in `synthetic/` on the remote, listed with image count, size and state; copy images + metadata or everything; warns if it's still being made), the training set, rejected images, the pilot, or any path. Runs land in your local data folder at the same path as on the server. Shows size first, checks free disk, resumable |
| `x` | Stop run | Stops the full run cleanly; finished images are kept and Full run resumes |
| `k` | SSH key setup | Creates a key and installs it on the remote so you never type the password again |
| `s` | Settings | Edit user/host/port/folder/generation config |

`?` shows help, `Esc` cancels a running command, `q` quits. When a command fails, the UI
explains the likely cause and the fix (wrong password, port, missing uv/tmux, Python headers,
GPU out of memory, manifest mismatch, …).

## How it works

- **One SSH connection, reused.** Connect opens an SSH "control master" connection. Every
  other action runs over it, so there's no password per command. Uses `~/.ssh/camaware-*` sockets.
- **Each GAN config is its own run.** A run is found by its `gan_pipeline.sh … <config>` process and its
  `gan-<config>` window; a window named just `gan` (from the older one-session UI) is still recognised. Two
  configs that share an `output_dir` would write into the same folder: give a copied config a new one.
- **GPU jobs check on each other.** Full run, Sample run, Filter, Top up, Generation and Experiments warn and ask
  before starting while another of them is using the GPU (`pgrep` on the remote).
- **The full run lives on the remote.** `scripts/remote_full_run.sh` runs inside tmux: it builds
  the manifest (refusing to change an existing one), then generates. The UI only starts,
  watches and stops it.
- **Downloads mirror the server.** A run at `<data root>/synthetic/schnell_i2i_v1/` on the remote lands at
  `data/synthetic/schnell_i2i_v1/` locally (or under `$CAMAWAREMOE_DATA_ROOT`), so training code uses the same
  relative paths everywhere. rsync skips files you already have, so a stopped download just continues.
- **Status reads files the generator writes:** `progress.json` (updated every batch),
  `generate.log`, plus `tmux` and `nvidia-smi`.

## Development

```bash
cd tools/remote-cli
npm test            # unit tests + UI tests with a fake SSH runner (no machine needed)
npm run typecheck
npm start           # same as scripts/remote
```

Code: `src/actions.ts` (menu actions and their remote commands), `src/app.tsx` (UI),
`src/ssh.ts` (connection, commands, rsync), `src/status.tsx`, `src/errors.ts` (failure hints).
