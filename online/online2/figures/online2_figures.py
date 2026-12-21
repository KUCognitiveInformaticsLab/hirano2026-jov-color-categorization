"""Online2 figures of Appendix D.

    crosstab_original_vs_253.pdf   Figure D.3
    lab_online2_comparison.pdf     Figure D.4 (laboratory bars computed from data/main with the code of Figure C.1)
    crosshue_correlation.pdf       Figure D.5

Inputs: ../analysis/output/ (run online2_analysis.py first) and the main-experiment raw data.
Stimulus thumbnails are drawn only if stimuli/<id>.png exist; the images are not distributed.

Run:  python online2_figures.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
import seaborn as sns

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
RES = STUDY / "analysis" / "output"
STIM = STUDY / "stimuli"
OUT = HERE / "output"
sys.path.insert(0, str(REPO / "analysis" / "main"))
import Fig_PerceptualType_Proportion as lab_types

HUES = [0, 70, 120, 180, 250, 300]
HUE_LABELS = [0, 72, 119, 180, 253, 299]
ONLINE_ORDER = ["WC", "CC", "AA", "CD", "OTHER"]
TO_TYPE = {"WC": "DRC", "CC": "BC", "CD": "LRC", "AA": "BA", "OTHER": "OTHER"}
FULL_NAMES = {"DRC": "Darker-region chromatic", "BC": "Opposing chromatic",
              "BA": "Both achromatic", "LRC": "Lighter-region chromatic"}
BAR_ALPHA, BAR_WIDTH = 0.92, 0.7


def thumbnail(ax, name):
    if (STIM / name).exists():
        ax.imshow(Image.open(STIM / name).convert("RGB"), interpolation="lanczos")
    ax.axis("off")


def crosstab_figure():
    ct = pd.read_csv(RES / "crosstab_original_253.csv", index_col=0)
    st = pd.read_csv(RES / "crosstab_original_253_rho.csv").iloc[0]
    rho, lo, hi, n = st.rho, st.ci_low, st.ci_high, int(st.n)
    rows, cols = list(ct.index), list(ct.columns)
    table = ct.values
    names = {"WC": "White–Gold", "CC": "Blue–Brown", "CD": "Blue–Black", "OTHER": "Other"}
    fig = plt.figure(figsize=(4.6, 2.2))
    ax = fig.add_axes([0.30, 0.24, 0.46, 0.56])
    ax_o = fig.add_axes([0.06, 0.18, 0.115, 0.56]); thumbnail(ax_o, "original.png")
    ax_o.set_title("Original\n(Black background)", fontsize=6, pad=2)
    ax_s = fig.add_axes([0.80, 0.03, 0.115, 0.44]); thumbnail(ax_s, "h250.png")
    ax_s.set_title("Our stimulus\n(253°, chroma shift +2)", fontsize=6, pad=2, loc="center")
    norm = matplotlib.colors.PowerNorm(gamma=0.5, vmin=0, vmax=table.max())
    ax.imshow(table, cmap="Blues", norm=norm, aspect="equal", interpolation="nearest")
    for i in range(3):
        for j in range(4):
            ax.text(j, i, str(table[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if norm(table[i, j]) > 0.6 else "black")
    ax.set_xticks(range(4)); ax.set_xticklabels([names[c].replace("–", "–\n") for c in cols], fontsize=7)
    ax.set_yticks(range(3)); ax.set_yticklabels([names[r] for r in rows], fontsize=7)
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
    ax.grid(which="minor", color="black", linewidth=0.6); ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Response to our stimulus", fontsize=7.5, labelpad=1)
    ax.set_title(f"ρ = {rho:.2f} [{lo:.2f}, {hi:.2f}]  (n = {n})", fontsize=8.5, pad=4)
    fig.savefig(OUT / "crosstab_original_vs_253.pdf", dpi=600)
    plt.close(fig)


def lab_proportions():
    raw = lab_types.load_raw_responses()
    raw = raw[(raw.obje == "dress") & (raw.alpha == 10)]
    result = {}
    for hue in HUES:
        block = raw[raw.hue == hue]
        kinds = Counter(lab_types._type_from_binary(*lab_types._binarize_group(g)) for _, g in block.groupby("participant"))
        n = sum(kinds.values())
        result[hue] = {t: kinds[t] / n for t in lab_types.TYPE_ORDER}
    return result


def stacked_bar(ax, x, proportions, palette, online):
    bottom = 0
    for code in (ONLINE_ORDER if online else lab_types.TYPE_ORDER):
        kind = TO_TYPE[code] if online else code
        value = proportions.get(code, 0)
        other = kind == "OTHER"
        ax.bar(x, value, bottom=bottom, width=BAR_WIDTH, color="white" if other else palette[kind], alpha=BAR_ALPHA,
               edgecolor="#555555" if other else "none", linewidth=.6 if other else 0, hatch="////" if other else None)
        bottom += value


def comparison_figure():
    counts = pd.read_csv(RES / "category_counts.csv")
    lab = lab_proportions()
    fig = plt.figure(figsize=(6.6, 4.7))
    grid = fig.add_gridspec(2, 3, left=.055, right=.985, top=.965, bottom=.03, hspace=.05, wspace=.26)
    for i, (hue, label) in enumerate(zip(HUES, HUE_LABELS)):
        sid = f"h{hue:03}"
        palette = dict(zip(lab_types.TYPE_ORDER, [list(map(float, c)) for c in lab_types.type_colors(hue)]))
        sub = grid[i // 3, i % 3].subgridspec(2, 2, height_ratios=[1, .40], width_ratios=[.8, 1.5], wspace=.55, hspace=.55)
        im = fig.add_subplot(sub[0, 0]); ax = fig.add_subplot(sub[0, 1]); key = fig.add_subplot(sub[1, :]); key.axis("off")
        thumbnail(im, f"{sid}.png"); im.set_title(f"{label}°", fontsize=12)
        stacked_bar(ax, 0, lab[hue], palette, online=False)
        ns = []
        for x, coding in [(1, "raw"), (2, "coded")]:
            b = counts[(counts.stimulus_id == sid) & (counts["sample"] == "primary") & (counts.coding == coding)]
            ns.append(str(b.n.iloc[0]))
            stacked_bar(ax, x, dict(zip(b.code, b.proportion)), palette, online=True)
        ax.set_ylim(0, 1); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", ".5", "1"]); ax.grid(axis="y", alpha=.4)
        ax.set_xlim(-.6, 2.6); ax.tick_params(labelsize=8)
        ax.set_ylabel("Proportion", fontsize=10, labelpad=2)
        ax.set_xticks([0, 1, 2], ["Lab\n27", "Raw\n" + ns[0], "Coded\n" + ns[1]], fontsize=8)
        patches = [Patch(facecolor=palette[t], alpha=BAR_ALPHA, label=FULL_NAMES[t]) for t in lab_types.TYPE_ORDER[::-1]]
        patches.append(Patch(facecolor="white", edgecolor="#555555", hatch="////", label="Other"))
        key.legend(handles=patches, loc="center", ncol=1, fontsize=7, frameon=False, handlelength=1, labelspacing=.3, borderpad=0)
    fig.savefig(OUT / "lab_online2_comparison.pdf", dpi=250)
    plt.close(fig)


def crosshue_figure():
    corr = pd.read_csv(RES / "crosshue_correlations.csv")
    hs = sorted(set(corr.hue_a) | set(corr.hue_b))
    A = pd.DataFrame(np.nan, index=hs, columns=hs)
    for _, r in corr.iterrows():
        A.loc[r.hue_a, r.hue_b] = A.loc[r.hue_b, r.hue_a] = r.rho
    for h in hs:
        A.loc[h, h] = 1.0
    mask = np.triu(np.ones_like(A, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(3.7, 3.0))
    sns.heatmap(A, mask=mask, annot=True, fmt=".2g", cmap="coolwarm", vmin=-1, vmax=1, annot_kws={"size": 10},
                cbar_kws={"ticks": [-1, -.75, -.5, -.25, 0, .25, .5, .75, 1]}, ax=ax)
    ax.set_xticklabels([str(int(h)) for h in hs], rotation=0)
    ax.set_yticklabels([str(int(h)) for h in hs], rotation=0)
    ax.set_xlabel(""); ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUT / "crosshue_correlation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    crosstab_figure()
    comparison_figure()
    crosshue_figure()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))
