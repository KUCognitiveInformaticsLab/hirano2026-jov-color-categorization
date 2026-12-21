"""Figures 6 and 7: psychometric data and fits of Participants A (Sub120) and B (Sub107), and the boundaries and
midpoints of all participants on the common axis t. The stimulus strip of Figure 6 is drawn only if
stimuli/images/ exists.
Output: output/figures/ (Fig06_*, Fig_BoundaryMidpoint_Combined = Figure 7)
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pylab
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, ANA)
from config import OBJE_LIST, HUE_LIST, SUB_LIST, OBJE_NAME_LIST
from reliability import load_trials

OUT = os.path.join(HERE, "output", "figures")
os.makedirs(OUT, exist_ok=True)

HUE_MEAS = {0: 0.0, 70: 72.0, 120: 119.0, 180: 180.0, 250: 253.0, 300: 299.0}
LOOK = pd.read_csv(os.path.join(HERE, "output", "measured_dC_lookup.csv"))
BND = pd.read_csv(os.path.join(HERE, "output", "boundaries_recomputed.csv"))

C_LIGHT = "#E08214"
C_DARK = "#2C7BB6"
C_PA = "#D62728"
C_PB = "#2CA02C"
MARK_CLAMP = False


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def luv_to_srgb(L, u, v, wp=(0.95047, 1.0, 1.08883)):
    Xn, Yn, Zn = wp
    un = 4 * Xn / (Xn + 15 * Yn + 3 * Zn); vn = 9 * Yn / (Xn + 15 * Yn + 3 * Zn)
    Y = np.where(L > 8, ((L + 16) / 116) ** 3, L * (3 / 29) ** 3) * Yn
    up = u / (13 * L) + un; vp = v / (13 * L) + vn
    X = Y * 9 * up / (4 * vp); Z = Y * (12 - 3 * up - 20 * vp) / (4 * vp)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(M @ np.vstack([X, Y, Z]), 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1).T


BAR_W = 0.020
BAR_GAP = 0.012


def add_hue_bar(fig, ax, chroma=78.0, L=60.0):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 - BAR_GAP - BAR_W, pos.y0, BAR_W, pos.height])
    y0, y1 = ax.get_ylim()
    lo, hi = min(y0, y1), max(y0, y1)
    th = np.linspace(lo, hi, 721)
    rgb = luv_to_srgb(np.full_like(th, L),
                      chroma * np.cos(np.deg2rad(th % 360)), chroma * np.sin(np.deg2rad(th % 360)))
    cax.imshow(rgb.reshape(-1, 1, 3), origin="lower", aspect="auto", extent=[0, 1, lo, hi])
    cax.set_ylim(y0, y1); cax.set_xlim(0, 1)
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(.4); s.set_color("0.6")
    for y in ax.get_yticks():
        if min(y0, y1) <= y <= max(y0, y1):
            cax.plot([0, 1], [y, y], color="white", lw=1.3, zorder=5, solid_capstyle="butt",
                      path_effects=[pe.withStroke(linewidth=2.6, foreground="black")])
    return cax


HUE_SEQ = HUE_LIST + HUE_LIST[:1]
YPOS = [HUE_MEAS[h] for h in HUE_LIST] + [360.0]


def _series(ax, vals_by_hue, colour, label, jitter, dot_alpha=.45, band=False):
    if band:
        for y, vals in zip(YPOS, vals_by_hue):
            v = np.asarray([x for x in vals if not np.isnan(x)])
            ax.scatter(v, np.full(len(v), y) + np.random.uniform(-jitter, jitter, len(v)),
                       s=18, color=colour, alpha=.5, lw=0, zorder=3)
        m = np.array([np.nanmean(v) for v in vals_by_hue])
        sd = np.array([np.nanstd(v) for v in vals_by_hue])
        ax.fill_betweenx(YPOS, m - sd, m + sd, color=colour, alpha=.13, lw=0, zorder=1)
        ax.plot(m, YPOS, color=colour, lw=1.6, zorder=9)
        ax.scatter(m, YPOS, s=46, color=colour, edgecolor="white", lw=1.0, zorder=10, label=label)
        return
    for y, vals in zip(YPOS, vals_by_hue):
        v = np.asarray([x for x in vals if not np.isnan(x)])
        ax.scatter(v, np.full(len(v), y) + np.random.uniform(-jitter, jitter, len(v)),
                   s=9, color=colour, alpha=dot_alpha, lw=0, zorder=2)
    m = np.array([np.nanmean(v) for v in vals_by_hue])
    sd = np.array([np.nanstd(v) for v in vals_by_hue])
    ax.plot(m, YPOS, color=colour, lw=2.0, alpha=.9, zorder=3)
    ax.hlines(y=YPOS, xmin=m - sd, xmax=m + sd, color=colour, lw=3.0, alpha=.85, zorder=999)
    ax.scatter(m - sd, YPOS, color=colour, s=24, zorder=1000)
    ax.scatter(m + sd, YPOS, color=colour, s=24, zorder=1000)
    ax.scatter(m, YPOS, color=colour, s=64, zorder=1001, label=label)


def _finish(fig, ax, xlim, xlabel, mark_achromatic=True):
    if mark_achromatic:
        ax.axvline(x=0, color="black", linestyle="-", lw=1.5, zorder=1.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(378, -18)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel("Hue angle (degrees)", fontsize=15, labelpad=14)
    ax.set_yticks(YPOS)
    ax.set_yticklabels([f"{int(h)}°" for h in YPOS[:-1]] + ["0°/360°"], fontsize=12)
    pad_pt = (BAR_W + BAR_GAP + .006) * fig.get_size_inches()[0] * 72
    ax.tick_params(axis="y", pad=pad_pt, length=0)
    ax.tick_params(axis="x", labelsize=12)
    pylab.box(False)
    ax.grid(alpha=.5, color="0.55", lw=.7, zorder=1)
    add_hue_bar(fig, ax)


def fig08_midpoints():
    np.random.seed(1)
    vals = {(o, h): BND[(BND.obje == o) & (BND.hue == h)].midpoint.values
            for o in OBJE_LIST for h in HUE_LIST}
    lo = min(v.min() for v in vals.values()) - 3
    hi = max(v.max() for v in vals.values()) + 3
    for obje, name in zip(OBJE_LIST, OBJE_NAME_LIST):
        fig = plt.figure(figsize=(7, 3.26))
        ax = fig.add_axes([.235, .215, .745, .64])
        _series(ax, [vals[(obje, h)] for h in HUE_SEQ], "black", "Mean ± 1 SD", 5.0, .35)
        _finish(fig, ax, (lo, hi), r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)", mark_achromatic=False)
        if obje == "dress":
            ax.legend(handles=[Line2D([], [], ls="none", marker="o", color="black", ms=9,
                                      label="Mean ± 1 SD"),
                               Line2D([], [], ls="none", marker="o", color="black", ms=5.25,
                                      alpha=.45, label="individual observers")],
                      loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=14,
                      handletextpad=.4, columnspacing=1.0, frameon=False)
        save(fig, f"Fig08_midpoint_{obje}")


def fig07_boundaries():
    np.random.seed(1)
    L = {(o, h): BND[(BND.obje == o) & (BND.hue == h)].thr_light.values
         for o in OBJE_LIST for h in HUE_LIST}
    D = {(o, h): BND[(BND.obje == o) & (BND.hue == h)].thr_dark.values
         for o in OBJE_LIST for h in HUE_LIST}
    lo = min(v.min() for v in D.values()) - 3
    hi = max(v.max() for v in L.values()) + 3
    for obje, name in zip(OBJE_LIST, OBJE_NAME_LIST):
        fig = plt.figure(figsize=(7, 3.26))
        ax = fig.add_axes([.235, .215, .745, .64])
        _series(ax, [D[(obje, h)] for h in HUE_SEQ], C_DARK, "darker target", 8.0, band=True)
        _series(ax, [L[(obje, h)] for h in HUE_SEQ], C_LIGHT, "lighter target", 8.0, band=True)
        _finish(fig, ax, (lo, hi), r"$C^{*}_{\theta}$ (achromatic boundary)")
        if obje == "dress":
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=14,
                      markerscale=1.5, handletextpad=.4, columnspacing=1.0, frameon=False)
        save(fig, f"Fig07_boundary_{obje}")


def fig06(subA="Sub120", subB="Sub107", hue=250, obje="dress"):
    tr = load_trials()
    look = LOOK[LOOK.hue == hue].set_index("chroma_shift")
    people = [(subA, C_PA, "Participant A"), (subB, C_PB, "Participant B")]

    for target, ycol, dccol, tcol, tname in [
            ("light", "y_light", "dC_lighter", "thr_light", "lighter target"),
            ("dark", "y_dark", "dC_darker", "thr_dark", "darker target")]:
        fig = plt.figure(figsize=(16, 3.52))
        ax = fig.add_axes([.075, .235, .905, .73])
        xmin, xmax = np.inf, -np.inf
        levs = {}
        for sub, col, lab in people:
            d = tr[(tr.subject == sub) & (tr.obje == obje) & (tr.hue == hue)]
            dc = np.array([look.loc[int(k), dccol] for k in d.alpha.values / 5.0])
            y = d[ycol].values
            xmin, xmax = min(xmin, dc.min()), max(xmax, dc.max())
            levs[sub] = pd.DataFrame({"dc": dc, "y": y}).groupby("dc").y.mean()
            clf = LogisticRegression(C=1.0).fit(dc.reshape(-1, 1), y)
            b0, b1 = float(clf.intercept_[0]), float(clf.coef_[0][0])
            xs = np.linspace(dc.min(), dc.max(), 400)
            ax.plot(xs, 1 / (1 + np.exp(-(b0 + b1 * xs))), color=col, lw=2.5, zorder=9)
            pub = BND[(BND.obje == obje) & (BND.hue == hue) & (BND.subject == sub)]
            t_ = float(pub[tcol].iloc[0])
            clamped = bool(pub["clamped_light" if target == "light" else "clamped_dark"].iloc[0])
            ax.axvline(t_, color=col, lw=3, linestyle="--", zorder=5)
            if clamped and MARK_CLAMP:
                ax.text(t_ - 1.0, .70, "threshold clamped to the\nedge of the stimulus range",
                        color=col, fontsize=15, ha="right", va="bottom")
        (subA, colA, _), (subB, colB, _) = people
        levA, levB = levs[subA], levs[subB]
        for dcv in sorted(set(levA.index) | set(levB.index)):
            overlap = dcv in levA.index and dcv in levB.index and abs(levA[dcv] - levB[dcv]) < .04
            half = 0.22 if overlap else 0.0
            if dcv in levA.index:
                ax.scatter(dcv - half, levA[dcv], color=colA, zorder=10, s=60, marker="o")
            if dcv in levB.index:
                ax.scatter(dcv + half, levB[dcv], color=colB, zorder=10, s=60, marker="o")
        ax.axhline(0.5, color="gray", lw=0.8, linestyle=":", zorder=1)
        ax.axvline(0, color="black", lw=3, alpha=0.55, zorder=3)
        ax.set_xticks(np.arange(int(np.floor(xmin / 5) * 5), int(np.ceil(xmax / 5) * 5) + 1, 5))
        ax.grid(True, which="major", alpha=0.2, zorder=0)
        ax.set_xlim(xmin - 1, xmax + 1); ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel(r"$C^{*}_{\theta}$" + f" ({tname})", fontsize=20)
        ax.set_ylabel("Prob", fontsize=20)
        ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[Line2D([], [], color=C_PA, lw=2.5, marker="o", ms=9,
                                  label="Participant A"),
                           Line2D([], [], color=C_PB, lw=2.5, marker="o", ms=9,
                                  label="Participant B"),
                           Line2D([], [], color="0.35", lw=3, ls="--", label="threshold")],
                  fontsize=20, loc="upper left", framealpha=.92)
        save(fig, f"Fig06_panel_{target}")

    fig = plt.figure(figsize=(7.6, 1.0))
    ax = fig.add_axes([.10, .45, .87, .2])
    for lev in range(-5, 6):
        t = float(look.loc[lev, "t"])
        ax.plot([t, t], [0, .55], color="0.4", lw=1)
        ax.text(t, .95, str(lev), ha="center", va="bottom", fontsize=8, color="0.4")
    for sub, col, lab in people:
        pub = BND[(BND.obje == obje) & (BND.hue == hue) & (BND.subject == sub)]
        m = float(pub.midpoint.iloc[0])
        ax.plot([m], [0], "o", ms=9, color=col, zorder=5, clip_on=False)
        ax.text(m, -1.5, lab, ha="center", va="top", fontsize=9, color=col)
    ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_xlim(-30, 32)
    ax.tick_params(labelsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel(r"$C^{*}_{\theta}$ (achromatic boundary midpoint)", fontsize=11, labelpad=16)
    save(fig, "Fig06_ruler")


def _panel_series(ax, obje, kind):
    if kind == "boundary":
        _series(ax, [BND[(BND.obje == obje) & (BND.hue == h)].thr_dark.values for h in HUE_SEQ],
                C_DARK, "darker target", 8.0, band=True)
        _series(ax, [BND[(BND.obje == obje) & (BND.hue == h)].thr_light.values for h in HUE_SEQ],
                C_LIGHT, "lighter target", 8.0, band=True)
    else:
        _series(ax, [BND[(BND.obje == obje) & (BND.hue == h)].midpoint.values for h in HUE_SEQ],
                "black", "Mean ± 1 SD", 8.0, band=True)


def combined(kind, fname, xlabel):
    np.random.seed(1)
    if kind == "boundary":
        lo = min(BND[BND.obje == o].thr_dark.min() for o in OBJE_LIST) - 3
        hi = max(BND[BND.obje == o].thr_light.max() for o in OBJE_LIST) + 3
    else:
        lo = BND.midpoint.min() - 3
        hi = BND.midpoint.max() + 3
    fig = plt.figure(figsize=(7, 14.5))
    h, gap, bottom = .162, .0225, .050
    for r, (obje, name) in enumerate(zip(OBJE_LIST, OBJE_NAME_LIST)):
        y0 = bottom + (4 - r) * (h + gap)
        ax = fig.add_axes([.235, y0, .745, h])
        _panel_series(ax, obje, kind)
        _finish(fig, ax, (lo, hi), xlabel if r == 4 else "", mark_achromatic=(kind == "boundary"))
        ax.set_title(name, fontsize=15, loc="left", pad=4)
        if r < 4:
            ax.set_xticklabels([])
            ax.set_xlabel("")
        if r != 2:
            ax.set_ylabel("")
        if r == 0:
            extra = [] if kind == "boundary" else [
                Line2D([], [], ls="none", marker="o", color="black", ms=3.5, alpha=.45,
                       label="individual observers")]
            h_, l_ = ax.get_legend_handles_labels()
            ax.legend(handles=h_ + extra, loc="lower left", bbox_to_anchor=(0, 1.12),
                      ncol=2, fontsize=11, frameon=False)
    save(fig, fname)


def combined_two_col(fname="Fig_BoundaryMidpoint_Combined"):
    np.random.seed(1)
    lo_b = min(BND[BND.obje == o].thr_dark.min() for o in OBJE_LIST) - 3
    hi_b = max(BND[BND.obje == o].thr_light.max() for o in OBJE_LIST) + 3
    lo_m = BND.midpoint.min() - 3
    hi_m = BND.midpoint.max() + 3
    lims = {"boundary": (lo_b, hi_b), "midpoint": (lo_m, hi_m)}
    xlabels = {"boundary": r"$C^{*}_{\theta}$ (achromatic boundary)",
               "midpoint": r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)"}
    col_x = {"boundary": .130, "midpoint": .615}
    col_w = .345
    h, gap, bottom = .158, .0205, .045
    top = bottom + 5 * (h + gap)

    fig = plt.figure(figsize=(13, 14.5))
    for kind in ("boundary", "midpoint"):
        fig.text(col_x[kind] + col_w / 2, top + .045,
                  "Achromatic boundary" if kind == "boundary" else "Achromatic boundary midpoint",
                  ha="center", fontsize=17, weight="bold")
    for r, (obje, name) in enumerate(zip(OBJE_LIST, OBJE_NAME_LIST)):
        y0 = bottom + (4 - r) * (h + gap)
        for kind in ("boundary", "midpoint"):
            ax = fig.add_axes([col_x[kind], y0, col_w, h])
            _panel_series(ax, obje, kind)
            _finish(fig, ax, lims[kind], xlabels[kind] if r == 4 else "", mark_achromatic=(kind == "boundary"))
            if kind == "boundary":
                ax.set_title(name, fontsize=15, loc="left", pad=4)
            if r < 4:
                ax.set_xticklabels([]); ax.set_xlabel("")
            if r != 2:
                ax.set_ylabel("")
            if r == 0:
                extra = [] if kind == "boundary" else [
                    Line2D([], [], ls="none", marker="o", color="black", ms=6, alpha=.45,
                           label="individual observers")]
                h_, l_ = ax.get_legend_handles_labels()
                ax.legend(handles=h_ + extra, loc="lower left", bbox_to_anchor=(0, 1.10),
                          ncol=2, fontsize=14, markerscale=1.5, handletextpad=.4,
                          columnspacing=1.0, frameon=False)
    save(fig, fname)


def fig06_combined(subA="Sub120", subB="Sub107", hue=250, obje="dress"):
    tr = load_trials()
    look = LOOK[LOOK.hue == hue].set_index("chroma_shift")
    people = [(subA, C_PA, "Participant A"), (subB, C_PB, "Participant B")]
    fig = plt.figure(figsize=(16, 13.0))

    sdir = os.path.join(ANA, "..", "..", "stimuli", "images", f"{obje}_hue+{hue}")
    axs = fig.add_axes([.075, .765, .905, .215]); axs.axis("off")
    axs.set_xlim(-34, 32); axs.set_ylim(0, 1)
    for lev in range(-5, 6):
        f = os.path.join(sdir, f"alpha_{lev*5}.png")
        if os.path.exists(f):
            t = float(look.loc[lev, "t"])
            axs.imshow(mpimg.imread(f), extent=[t - 2.4, t + 2.4, .06, 1], aspect="auto")

    axr = fig.add_axes([.075, .700, .905, .045])
    for lev in range(-5, 6):
        t = float(look.loc[lev, "t"])
        axr.plot([t, t], [0, .5], color="0.45", lw=1.5)
        axr.text(t, .62, str(lev), ha="center", va="bottom", fontsize=15, color="0.45")
    for sub, col, lab in people:
        m = float(BND[(BND.obje == obje) & (BND.hue == hue) & (BND.subject == sub)].midpoint.iloc[0])
        axr.plot([m], [0], "o", ms=15, color=col, zorder=5, clip_on=False)
        axr.text(m, -1.15, lab, ha="center", va="top", fontsize=16, color=col)
    axr.set_ylim(0, 1); axr.set_yticks([]); axr.set_xlim(-34, 32)
    axr.tick_params(labelsize=16)
    axr.spines[["top", "right", "left"]].set_visible(False)
    axr.text(-33.5, .62, "chroma shift", fontsize=15, color="0.45", ha="left", va="bottom")
    axr.set_xlabel(r"$C^{*}_{\theta}$ (achromatic boundary midpoint)", fontsize=17, labelpad=34)

    for k, (target, ycol, dccol, tcol, tname) in enumerate([
            ("light", "y_light", "dC_lighter", "thr_light", "lighter target"),
            ("dark", "y_dark", "dC_darker", "thr_dark", "darker target")]):
        ax = fig.add_axes([.075, .375 - k * .295, .905, .215])
        xmin, xmax = np.inf, -np.inf
        levs = {}
        for sub, col, lab in people:
            d = tr[(tr.subject == sub) & (tr.obje == obje) & (tr.hue == hue)]
            dc = np.array([look.loc[int(v), dccol] for v in d.alpha.values / 5.0])
            y = d[ycol].values
            xmin, xmax = min(xmin, dc.min()), max(xmax, dc.max())
            levs[sub] = pd.DataFrame({"dc": dc, "y": y}).groupby("dc").y.mean()
            clf = LogisticRegression(C=1.0).fit(dc.reshape(-1, 1), y)
            b0, b1 = float(clf.intercept_[0]), float(clf.coef_[0][0])
            xs = np.linspace(dc.min(), dc.max(), 400)
            ax.plot(xs, 1 / (1 + np.exp(-(b0 + b1 * xs))), color=col, lw=2.5, zorder=9)
            t_ = float(BND[(BND.obje == obje) & (BND.hue == hue) &
                           (BND.subject == sub)][tcol].iloc[0])
            ax.axvline(t_, color=col, lw=3, ls="--", zorder=5)
        (subA, colA, _), (subB, colB, _) = people
        levA, levB = levs[subA], levs[subB]
        for dcv in sorted(set(levA.index) | set(levB.index)):
            overlap = dcv in levA.index and dcv in levB.index and abs(levA[dcv] - levB[dcv]) < .04
            half = 0.22 if overlap else 0.0
            if dcv in levA.index:
                ax.scatter(dcv - half, levA[dcv], color=colA, zorder=10, s=60)
            if dcv in levB.index:
                ax.scatter(dcv + half, levB[dcv], color=colB, zorder=10, s=60)
        ax.axhline(.5, color="gray", lw=.8, ls=":", zorder=1)
        ax.axvline(0, color="black", lw=3, alpha=.55, zorder=3)
        ax.set_xticks(np.arange(int(np.floor(xmin / 5) * 5), int(np.ceil(xmax / 5) * 5) + 1, 5))
        ax.grid(True, alpha=.2, zorder=0)
        ax.set_xlim(xmin - 1, xmax + 1); ax.set_ylim(-.05, 1.08)
        ax.set_xlabel(r"$C^{*}_{\theta}$" + f" ({tname})", fontsize=20)
        ax.set_ylabel("Prob", fontsize=20)
        ax.set_yticks([0, .5, 1]); ax.tick_params(labelsize=20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(tname, fontsize=20, loc="left", pad=6)
        if k == 0:
            ax.legend(handles=[Line2D([], [], color=C_PA, lw=2.5, marker="o", ms=9,
                                      label="Participant A"),
                               Line2D([], [], color=C_PB, lw=2.5, marker="o", ms=9,
                                      label="Participant B"),
                               Line2D([], [], color="0.35", lw=3, ls="--", label="threshold")],
                      fontsize=18, loc="upper left", framealpha=.92)
    save(fig, "Fig06_combined")


if __name__ == "__main__":
    fig06()
    fig07_boundaries()
    fig08_midpoints()
    fig06_combined()
    combined("boundary", "Fig07_combined", r"$C^{*}_{\theta}$ (achromatic boundary)")
    combined("midpoint", "Fig08_combined", r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)")
    combined_two_col()
