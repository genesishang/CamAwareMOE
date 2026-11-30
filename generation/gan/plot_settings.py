"""Real vs generated, setting by setting: the main check that GAN 1 gets each camera setting right.

    python -m generation.gan.plot_settings --config configs/generate/gan_es_v2.yaml
    python -m generation.gan.plot_settings --config ... --checkpoint G_epoch08.pt

Reads the per-setting table generation.gan.evaluate wrote (model/eval_per_setting{tag}.csv) and draws
three panels, brightness, noise and sharpness. Each dot is one camera setting under one light (or one
light's auto-exposure shots): x = the real photos' average, y = the generated images' average, on
held-out scenes. Dots on the diagonal mean the generator reproduces that setting's effect exactly; each
panel also gives the median generated / real ratio and the correlation. Writes
model/settings_scatter{tag}.png (gan_es configs only: CycleGAN has no settings).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .common import checkpoint_tag, load_gan_config, model_dir, paired, resolve_checkpoint

# Categorical palette, first three slots, light mode.
GROUPS = [("Lights on", "#257de0", "o"), ("Lights off", "#f47230", "s"), ("Auto-exposure", "#00b894", "^")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = [("brightness", "Brightness", "linear"), ("noise", "Noise", "log"), ("sharpness", "Sharpness", "log")]


def group_of(camera):
    """'l1 auto' / 'l5 iso200 t0.0008 f5' -> its group. l1 = room lights on, l5 = off."""
    if camera.endswith(" auto"):
        return "Auto-exposure"
    return "Lights on" if camera.startswith("l1") else "Lights off"


def read_table(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} is empty.")
    return rows


def plot(rows, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    groups = np.array([group_of(r["camera"]) for r in rows])
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (key, name, scale) in zip(axes, PANELS, strict=True):
        real = np.array([float(r[f"real_{key}"]) for r in rows])
        fake = np.array([float(r[f"fake_{key}"]) for r in rows])
        if scale == "log":  # log axes need positive values
            real, fake = np.clip(real, 1e-9, None), np.clip(fake, 1e-9, None)
        lo, hi = min(real.min(), fake.min()), max(real.max(), fake.max())
        if scale == "log":
            lo, hi = lo / 1.3, hi * 1.3
            ax.set_xscale("log")
            ax.set_yscale("log")
            plain = FuncFormatter(lambda v, _: f"{v:g}")  # 0.01, not 10^-2
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(NullFormatter())
        else:
            pad = 0.05 * (hi - lo) or 0.05
            lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)  # perfect match
        for group, color, marker in GROUPS:
            m = groups == group
            if m.any():
                ax.scatter(real[m], fake[m], s=46, c=color, marker=marker, edgecolors="white",
                           linewidths=1.2, label=group, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ratio = np.median(fake / np.clip(real, 1e-9, None))
        x, y = (np.log(real), np.log(fake)) if scale == "log" else (real, fake)
        with np.errstate(invalid="ignore", divide="ignore"):  # nan when one side doesn't vary
            r = np.corrcoef(x, y)[0, 1] if len(rows) > 1 else float("nan")
        ax.set_title(name, color=TEXT, fontsize=14, loc="left", pad=22)
        ax.text(0, 1.03, f"generated ÷ real: {ratio:.2f} (median)   r = {r:.3f}",
                transform=ax.transAxes, color=TEXT2, fontsize=10.5)
        ax.set_xlabel("Real photos")
    axes[0].set_ylabel("Generated images")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=TEXT2, lw=1, ls=(0, (4, 3))))
    labels.append("Perfect match")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, -0.04), labelcolor=TEXT)
    fig.suptitle(title, x=0.06, ha="left", color=TEXT, fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="GAN config (default: configs/generate/gan_es_v2.yaml)")
    p.add_argument("--checkpoint", help="plot a snapshot's table (e.g. G_epoch08.pt) instead of last.pt's")
    p.add_argument("--out", help="image path (default: model/settings_scatter{tag}.png)")
    args = p.parse_args(argv)

    cfg = load_gan_config(args.config)
    if not paired(cfg):
        sys.exit("plot_settings is for the camera modes (gan_es, diff_es): the VizWiz ones make no camera settings.")
    tag = checkpoint_tag(cfg, resolve_checkpoint(cfg, args.checkpoint))
    table = model_dir(cfg) / f"eval_per_setting{tag}.csv"
    if not table.exists():
        sys.exit(f"No {table}: run python -m generation.gan.evaluate --config <this config>"
                 + (f" --checkpoint {args.checkpoint}" if args.checkpoint else "") + " first.")
    rows = read_table(table)
    out = Path(args.out) if args.out else model_dir(cfg) / f"settings_scatter{tag}.png"
    plot(rows, out, "Real vs generated, per camera setting (held-out scenes)")
    print(f"Saved {out} ({len(rows)} conditions: one dot per setting and light, plus auto-exposure per light).")


if __name__ == "__main__":
    main()
