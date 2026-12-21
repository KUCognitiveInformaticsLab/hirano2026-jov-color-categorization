"""Figure A.1: measured u*v* chromaticity of the 132 control stimuli.
Input:  output/MonitorGamut/cs160_luv_measurements.csv (from Fig_MonitorGamut_PolarPlot.py)
Output: output/MonitorGamut/AppendixA_MeasuredChromaticity.*
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import HUE_LIST, ensure_output_dirs, output_path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "output", "MonitorGamut", "cs160_luv_measurements.csv")

HUE_MEASURED = {0: "0°", 70: "72°", 120: "119°", 180: "180°", 250: "253°", 300: "299°"}

HUE_COLORS = {
    0:   "#e05050",
    70:  "#c8a000",
    120: "#30a030",
    180: "#00a0b0",
    250: "#4060d0",
    300: "#b040c0",
}
TARGET_MARKERS = {"lighter": "o", "darker": "s"}


def main():
    ensure_output_dirs()
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Run Fig_MonitorGamut_PolarPlot.py first.")
    df = pd.read_csv(CSV_PATH)

    fig, ax = plt.subplots(figsize=(6.4, 6.4))

    C_RINGS = np.arange(10, 51, 10)
    for c in C_RINGS:
        ax.add_patch(plt.Circle((0, 0), c, fill=False, color="0.75",
                                 lw=0.6, ls=(0, (1, 2)), zorder=0))
        ax.text(c * np.cos(np.radians(36)), c * np.sin(np.radians(36)),
                f"{c:g}", color="0.5", fontsize=8.5, ha="center", va="center",
                zorder=1, bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                     ec="none", alpha=0.9))

    for hue in HUE_LIST:
        color = HUE_COLORS[hue]
        sub = df[df["hue"] == hue]

        for target, marker in TARGET_MARKERS.items():
            tsub = sub[sub["target"] == target].sort_values("alpha")
            ax.plot(tsub["u"], tsub["v"], "-", color=color, lw=1.1,
                     alpha=0.85, zorder=2)
            ax.scatter(tsub["u"], tsub["v"], marker=marker, s=26,
                       color=color, edgecolors="white", linewidths=0.4,
                       zorder=3)

        nom = np.array([np.cos(np.radians(hue)), np.sin(np.radians(hue))])
        proj = sub["u"].values * nom[0] + sub["v"].values * nom[1]
        far = sub.iloc[np.argmax(proj)]
        d = np.hypot(far["u"], far["v"])
        lx, ly = far["u"] / d * (d + 5.5), far["v"] / d * (d + 5.5)
        ax.text(lx, ly, HUE_MEASURED[hue], color=color, fontsize=12,
                fontweight="bold", ha="center", va="center", zorder=4)

    ax.scatter([0], [0], marker="+", s=170, color="black", linewidths=1.8,
               zorder=5)

    lim = 58
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color="0.75", lw=0.6, zorder=1)
    ax.axvline(0, color="0.75", lw=0.6, zorder=1)
    ax.set_xlabel("C.I.E. u*", fontsize=14)
    ax.set_ylabel("C.I.E. v*", fontsize=14)
    ax.tick_params(labelsize=11)

    legend_handles = [
        Line2D([0], [0], marker="o", color="0.35", linestyle="",
               label="Lighter target", markersize=7),
        Line2D([0], [0], marker="s", color="0.35", linestyle="",
               label="Darker target", markersize=7),
        Line2D([0], [0], marker="+", color="black", linestyle="",
               label="Achromatic point\n(measured white)",
               markersize=11, markeredgewidth=1.8),
    ]
    ax.legend(handles=legend_handles, fontsize=9.5, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), framealpha=0.85, borderpad=0.8,
              labelspacing=1.0, handletextpad=1.0)

    fig.tight_layout()

    for ext in ("eps", "png"):
        path = output_path("MonitorGamut", f"AppendixA_MeasuredChromaticity.{ext}")
        fig.savefig(path, format=ext, bbox_inches="tight", dpi=300)
        print(f"  Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
