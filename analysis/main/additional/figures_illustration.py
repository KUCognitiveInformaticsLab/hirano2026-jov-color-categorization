"""Top-left illustration panels of Figures 10 and 11 (midpoints of all participants, two participants highlighted).
Output: output/figures/Fig10_illustration_objects_hue0.*, Fig11_illustration_dress_hues.*
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pylab
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures_boundaries as F
from config import OBJE_LIST, HUE_LIST, OBJE_NAME_LIST

XL = r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)"
lo = F.BND.midpoint.min() - 3
hi = F.BND.midpoint.max() + 3


EXAMPLE = [("Sub101", "#7B3294"), ("Sub117", "#1B9E77")]


def _dots(ax, vals_by_row, ypos, jitter, sub_by_row):
    for y, v in zip(ypos, vals_by_row):
        v = np.asarray([x for x in v if not np.isnan(x)])
        ax.scatter(v, np.full(len(v), y) + np.random.uniform(-jitter, jitter, len(v)),
                   s=22, color="0.35", alpha=.35, lw=0, zorder=3)
    for sub, col in EXAMPLE:
        xs = [dict(zip(sb, v))[sub] for sb, v in zip(sub_by_row, vals_by_row)]
        ax.plot(xs, ypos, color=col, lw=1.8, alpha=.9, zorder=8)
        ax.scatter(xs, ypos, s=34, color=col, edgecolor="white", lw=.8, zorder=9)
    m = [np.nanmean(v) for v in vals_by_row]
    ax.scatter(m, ypos, s=70, color="black", edgecolor="white", lw=1.2, zorder=10, marker="D")


def _legend(ax, anchor=None):
    kw = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color="0.35", ms=6.5, alpha=.5,
                              label="individual observers"),
                       Line2D([], [], ls="none", marker="D", color="black", ms=7, label="mean"),
                       Line2D([], [], color=EXAMPLE[0][1], lw=2, marker="o", ms=5, label="two example observers")],
              fontsize=14, handletextpad=.3, columnspacing=1.2, frameon=False, ncol=3, borderaxespad=.2, **kw)


def fig10_objects_hue0():
    np.random.seed(1)
    fig = plt.figure(figsize=(10, 3))
    ax = fig.add_axes([.12, .24, .86, .64])
    ypos = np.arange(len(OBJE_LIST))[::-1]
    sl = [F.BND[(F.BND.obje == o) & (F.BND.hue == 0)] for o in OBJE_LIST]
    rows = [d.midpoint.values for d in sl]
    _dots(ax, rows, ypos, .12, [d.subject.values for d in sl])
    ax.set_xlim(lo, hi); ax.set_ylim(-.6, len(OBJE_LIST) - .4)
    ax.set_yticks(ypos); ax.set_yticklabels(OBJE_NAME_LIST, fontsize=18)
    ax.set_xlabel(XL, fontsize=15); ax.tick_params(axis="x", labelsize=16); ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="gray", ls="--", lw=1, alpha=.4, zorder=1)
    ax.grid(alpha=.5, color="0.55", lw=.7, zorder=0); pylab.box(False)
    _legend(ax)
    F.save(fig, "Fig10_illustration_objects_hue0")


def fig11_dress_hues():
    np.random.seed(1)
    fig = plt.figure(figsize=(10, 3))
    ax = fig.add_axes([.20, .24, .78, .64])
    sl = [F.BND[(F.BND.obje == "dress") & (F.BND.hue == h)] for h in F.HUE_SEQ]
    rows = [d.midpoint.values for d in sl]
    _dots(ax, rows, F.YPOS, 6.0, [d.subject.values for d in sl])
    F._finish(fig, ax, (lo, hi), XL, mark_achromatic=False)
    ax.set_ylabel("Hue angle (°)", fontsize=13, labelpad=8)
    ax.tick_params(axis="x", labelsize=16)
    ax.set_yticklabels([f"{int(h)}°" for h in F.YPOS[:-1]] + ["0°/360°"], fontsize=14)
    _legend(ax)
    F.save(fig, "Fig11_illustration_dress_hues")


if __name__ == "__main__":
    fig10_objects_hue0()
    fig11_dress_hues()
