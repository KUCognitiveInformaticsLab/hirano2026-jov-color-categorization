"""Figure 9: boundary midpoints grouped by the colors reported for the original photographs
(Dress 253 deg, Shoe 180 deg), with the limits of the presented range.
Output: output/OriginalPerception_CSP_Boxplot/
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from config import (
    SUB_LIST, RANDOM_SEED,
    ensure_output_dirs, savefig,
    load_border_dc_data, build_alpha_to_chroma_maps,
)

np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR, PARTICIPANTS_CSV
OUT_SUBDIR = "OriginalPerception_CSP_Boxplot"


def load_sub_feature():
    sf = pd.read_csv(PARTICIPANTS_CSV)
    sf = sf[sf["SubID"].isin(SUB_LIST)].set_index("SubID")
    return sf


def jitter(n, width=0.15, seed=None):
    rng = np.random.RandomState(seed if seed is not None else RANDOM_SEED)
    return rng.uniform(-width, width, n)


def midpoint_limits(obje, hue):
    maps = build_alpha_to_chroma_maps()
    L, D = maps[(obje, hue, "lighter")], maps[(obje, hue, "darker")]
    lo = (float(L(-25)) + float(D(-25))) / 2
    hi = (float(L(25)) + float(D(25))) / 2
    return lo, hi


def mark_presented_range(ax, obje, hue, ylim):
    lo, hi = midpoint_limits(obje, hue)
    for a, b in [(ylim[0], lo), (hi, ylim[1])]:
        ax.axhspan(a, b, color="0.85", zorder=0, lw=0)
    for y in (lo, hi):
        ax.axhline(y, color="0.35", ls=":", lw=1.2, zorder=1)
    ax.text(0.02, (hi + ylim[1]) / 2, "clamp limit",
            transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=10, color="0.3", zorder=2)
    print(f"  {obje} {hue}: midpoint limits = [{lo:.2f}, {hi:.2f}]")
    return lo, hi


def plot_csp_strip_dress(ax, bl_df, bd_df, sf):
    groups = {"BK": [], "BB": [], "WG": []}
    for sub in SUB_LIST:
        dtype = sf.loc[sub, "dress_type"]
        csp = (bl_df.at[sub, "dress_250"] + bd_df.at[sub, "dress_250"]) / 2
        if dtype in groups:
            groups[dtype].append(csp)

    color_map = {"BK": "#3366CC", "BB": "#996633", "WG": "#FFD700"}
    positions = {"BK": 0, "BB": 1, "WG": 2}

    for dtype, vals in groups.items():
        x = positions[dtype]
        vals = np.array(vals)
        ax.scatter(np.full_like(vals, x) + jitter(len(vals)),
                   vals, color=color_map[dtype], edgecolors="black",
                   linewidth=0.5, s=60, zorder=10, alpha=0.8)
        if len(vals) > 1:
            ax.errorbar(x, np.mean(vals),
                        yerr=np.std(vals, ddof=1) / np.sqrt(len(vals)),
                        fmt="D", color="black", markersize=8, capsize=5, zorder=20)
        else:
            ax.scatter(x, vals[0], marker="D", color="black", s=50, zorder=20)

    U, p_mw = stats.mannwhitneyu(groups["BK"], groups["WG"], alternative="less")
    n1, n2 = len(groups["BK"]), len(groups["WG"])
    r_rb = 1 - 2 * U / (n1 * n2)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        [f"Blue-Black\n(n={len(groups['BK'])})",
         f"Blue-Brown\n(n={len(groups['BB'])})",
         f"White-Gold\n(n={len(groups['WG'])})"],
        fontsize=14)
    ax.set_xlabel("Response color type for the original", fontsize=16)
    ax.set_ylabel(r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)", fontsize=13)
    ax.set_title("Dress (hue = 253°)", fontsize=16, fontweight="bold")
    ax.set_ylim([-28, 32])
    mark_presented_range(ax, "dress", 250, (-28, 32))
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    return r_rb, p_mw


def plot_csp_strip_shoe(ax, bl_df, bd_df, sf):
    groups = {"TG": [], "WP": []}
    for sub in SUB_LIST:
        stype = sf.loc[sub, "shoe_type"]
        csp = (bl_df.at[sub, "shoe_180"] + bd_df.at[sub, "shoe_180"]) / 2
        if stype in groups:
            groups[stype].append(csp)

    color_map = {"TG": "#44AA99", "WP": "#CC6677"}
    positions = {"TG": 0, "WP": 1}

    for stype, vals in groups.items():
        x = positions[stype]
        vals = np.array(vals)
        ax.scatter(np.full_like(vals, x) + jitter(len(vals)),
                   vals, color=color_map[stype], edgecolors="black",
                   linewidth=0.5, s=60, zorder=10, alpha=0.8)
        if len(vals) > 1:
            ax.errorbar(x, np.mean(vals),
                        yerr=np.std(vals, ddof=1) / np.sqrt(len(vals)),
                        fmt="D", color="black", markersize=8, capsize=5, zorder=20)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        [f"Gray-Turquoise\n(n={len(groups['TG'])})",
         f"Pink-White\n(n={len(groups['WP'])})"],
        fontsize=14)
    ax.set_xlabel("Response color type for the original", fontsize=16)
    ax.set_ylabel(r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)", fontsize=13)
    ax.set_title("Shoe (hue = 180°)", fontsize=16, fontweight="bold")
    ax.set_ylim([-28, 32])
    mark_presented_range(ax, "shoe", 180, (-28, 32))
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.grid(axis="y", alpha=0.3)


def main():
    ensure_output_dirs()
    print("Loading data ...")
    sf = load_sub_feature()
    bl_df, bd_df = load_border_dc_data()

    print("Generating CSP correspondence figure ...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.subplots_adjust(wspace=0.38)

    r_rb, p_mw = plot_csp_strip_dress(axes[0], bl_df, bd_df, sf)
    plot_csp_strip_shoe(axes[1], bl_df, bd_df, sf)

    for ax, label in zip(axes.flat, ["(a)", "(b)"]):
        ax.text(0, 1.08, label, transform=ax.transAxes,
                fontsize=15, fontweight="bold", va="top")

    savefig(fig, OUT_SUBDIR, "Fig_CSP_OriginalCorrespondence")
    plt.close(fig)

    print(f"\nDress hue=253°: rank-biserial r = {r_rb:.3f}, p(MW BK<WG) = {p_mw:.4f}")
    print("Done.")


if __name__ == "__main__":
    main()
