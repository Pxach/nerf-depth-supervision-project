"""Shared figure style and plot helpers for notebooks 02-04.

Colour by job:
  * method (identity): baseline = neutral grey (the reference), depth-supervised = blue
  * lambda (ordered magnitude): one-hue blue ramp, light -> dark
  * scenes are separated into panels (small multiples), never extra hues
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BASELINE = "#8a8880"
DEPTH = "#2a78d6"
ORANGE = "#eb6834"                    # second categorical slot (used only for a 2nd identity)
LAM_RAMP = {0.01: "#86b6ef", 0.1: "#3987e5", 1.0: "#184f95"}
METHOD_COLORS = {"baseline": BASELINE, "depth": DEPTH}

LABELS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓",
          "depth_mae": "Depth MAE ↓", "depth_rmse": "Depth RMSE ↓", "depth_absrel": "Depth AbsRel ↓",
          "chamfer": "Chamfer distance ↓", "accuracy": "Accuracy (dist.) ↓",
          "completeness": "Completeness (dist.) ↓", "fscore": "F-score ↑",
          "heldout_absrel": "Held-out COLMAP AbsRel ↓"}


def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 6,
        "font.family": "sans-serif",
    })


def lam_color(lam):
    return BASELINE if lam == 0 else LAM_RAMP.get(float(lam), DEPTH)


def views_axis(ax, views):
    ax.set_xscale("log")
    ax.set_xticks(sorted(views))
    ax.set_xticklabels([str(v) for v in sorted(views)])
    ax.minorticks_off()
    ax.set_xlabel("training views")


def metric_vs_views(ax, df, metric, group, colors, label_fmt=str, direct_labels=True):
    """One line per group value (e.g. method or lam); mean +/- std over seeds if several."""
    for g, d in df.groupby(group, sort=True):
        s = d.groupby("n_views")[metric].agg(["mean", "std", "count"]).sort_index()
        c = colors(g) if callable(colors) else colors[g]
        ax.plot(s.index, s["mean"], "-o", color=c, label=label_fmt(g), markeredgecolor="#fcfcfb", markeredgewidth=1.5)
        if (s["count"] > 1).any():
            ax.fill_between(s.index, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), color=c, alpha=0.15, lw=0)
        if direct_labels and len(s):
            ax.annotate(label_fmt(g), (s.index[-1], s["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
    views_axis(ax, df["n_views"].unique())
    ax.set_ylabel(LABELS.get(metric, metric))


def show_images(rows, titles=None, row_labels=None, size=2.4, suptitle=None):
    """rows: list of lists of HxWx3 (or HxW) arrays."""
    nr, nc = len(rows), max(len(r) for r in rows)
    fig, axs = plt.subplots(nr, nc, figsize=(size * nc, size * nr), squeeze=False)
    for i, r in enumerate(rows):
        for j in range(nc):
            ax = axs[i, j]
            ax.axis("off")
            if j < len(r) and r[j] is not None:
                ax.imshow(r[j], cmap="turbo" if r[j].ndim == 2 else None)
            if titles and i == 0 and j < len(titles):
                ax.set_title(titles[j], fontsize=9)
        if row_labels:
            axs[i, 0].text(-0.04, 0.5, row_labels[i], transform=axs[i, 0].transAxes, rotation=90,
                           ha="right", va="center", fontsize=9, color=INK2)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig
