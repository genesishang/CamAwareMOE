"""Real vs. generated, setting by setting: the main validity figure for generator 1.

    python -m gan.plot_settings --csv runs/gan_v2/eval_per_setting.csv --out figures/settings_scatter.png

Reads the per-setting table written by gan.eval_gan. Each dot is one camera setting (with
lights on or off) or the auto-exposure condition. x = real photos' average, y = generated
photos' average, on held-out scenes. Dots on the diagonal mean the generator reproduces
that setting's effect exactly.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Reference categorical palette, first three slots (validated all-pairs for scatter), light mode.
GROUPS = [("Lights on", "#257de0", "o"), ("Lights off", "#f47230", "s"), ("Auto-exposure", "#00b894", "^")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = [("b", "Brightness", "linear"), ("s", "Noise", "log"), ("sh", "Sharpness", "log")]


def group_of(setting):
    s = str(setting)
    if "auto" in s:
        return "Auto-exposure"
    return "Lights on" if s.startswith("l1") else "Lights off"   # l1 = lights on (measured)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/gan_v2/eval_per_setting.csv")
    ap.add_argument("--out", default="figures/settings_scatter.png")
    args = ap.parse_args()

    per = pd.read_csv(args.csv, header=[0, 1], index_col=0)
    groups = per.index.map(group_of)

    plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (k, title, scale) in zip(axes, PANELS):
        real, fake = per[("real", k)].to_numpy(), per[("fake", k)].to_numpy()
        lo, hi = min(real.min(), fake.min()), max(real.max(), fake.max())
        if scale == "log":
            lo, hi = lo / 1.3, hi * 1.3
            ax.set_xscale("log"); ax.set_yscale("log")
            plain = FuncFormatter(lambda v, _: f"{v:g}")          # 0.01, not 10^-2
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(NullFormatter())
        else:
            pad = 0.05 * (hi - lo); lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)   # perfect match
        for name, color, marker in GROUPS:
            m = groups == name
            if m.any():
                ax.scatter(real[m], fake[m], s=46, c=color, marker=marker, edgecolors="white",
                           linewidths=1.2, label=name, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ratio = np.median(fake / np.clip(real, 1e-9, None))
        r = np.corrcoef(np.log(real) if scale == "log" else real,
                        np.log(fake) if scale == "log" else fake)[0, 1]
        ax.set_title(title, color=TEXT, fontsize=14, loc="left", pad=22)
        ax.text(0, 1.03, f"generated ÷ real: {ratio:.2f} (median)   r = {r:.3f}",
                transform=ax.transAxes, color=TEXT2, fontsize=10.5)
        ax.set_xlabel("Real photos")
    axes[0].set_ylabel("Generated photos")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=TEXT2, lw=1, ls=(0, (4, 3))))
    labels.append("Perfect match")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, -0.04), labelcolor=TEXT)
    fig.suptitle("Generator 1 reproduces each camera setting's effect on unseen scenes",
                 x=0.06, ha="left", color=TEXT, fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white", bbox_inches="tight")
    print(f"saved {args.out}  ({len(per)} conditions: one dot per setting x light, plus auto-exposure)")


if __name__ == "__main__":
    main()
