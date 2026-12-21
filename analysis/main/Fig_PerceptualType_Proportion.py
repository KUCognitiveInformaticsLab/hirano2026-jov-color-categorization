"""Figures C.1 and C.2: proportions of response color types by hue axis and chroma shift.

Per participant and stimulus, each target is binarized over its three trials (majority) and the pair is
classified as darker-region chromatic (DRC), opposing chromatic (BC), both achromatic (BA) or lighter-region
chromatic (LRC). type_colors() gives the colors also used by the online-study figures.
Output: output/PerceptualType_Proportion/pub_realobjects.*, pub_control.* (stimulus thumbnails only if
stimuli/images/ exists)
"""
import os
import glob as glob_module
from collections import Counter

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    OBJE_LIST, HUE_LIST, SUB_LIST, OBJE_NAME_LIST,
    DATA_DIR, STIMULUS_DIR, OUTPUT_DIR, RANDOM_SEED,
    ALPHA_SCALE, N_SUBJECTS,
    output_path, savefig, Luv2RGB,
)

np.random.seed(RANDOM_SEED)

SUBDIR = "PerceptualType_Proportion"
os.makedirs(os.path.join(OUTPUT_DIR, SUBDIR), exist_ok=True)

FS_TITLE  = 32
FS_LABEL  = 24
FS_TICK   = 20
FS_LEGEND = 18

ALPHA_LEVELS   = list(range(-25, 26, 5))
DISPLAY_LEVELS = [a // ALPHA_SCALE for a in ALPHA_LEVELS]

TYPE_ORDER = ["DRC", "BC", "BA", "LRC"]
TYPE_LABELS = {
    "LRC": "Lighter-region chromatic",
    "DRC": "Darker-region chromatic",
    "BC":  "Opposing chromatic",
    "BA":  "Both achromatic",
}

REAL_OBJE = ["dress", "shoe", "plate", "chair"]


def load_raw_responses():
    dfs = []
    for sub in SUB_LIST:
        paths = glob_module.glob(os.path.join(DATA_DIR, f"{sub}*.csv"))
        if not paths:
            print(f"  WARNING: no CSV found for {sub}, skipping")
            continue
        df = pd.read_csv(paths[0])
        mask = (
            df["Answer_light"].notna() &
            df["Answer_dark"].notna() &
            df["alpha"].notna()
        )
        df = df[mask].copy()
        df["participant"]   = sub
        df["rating_light"]  = -df["Answer_light"]
        df["rating_dark"]   = -df["Answer_dark"]
        dfs.append(df[["participant", "obje", "hue", "alpha",
                        "rating_light", "rating_dark"]])
    combined = pd.concat(dfs, ignore_index=True)
    combined["alpha"] = combined["alpha"].astype(int)
    return combined


def _binarize_group(group):
    b_light = int((group["rating_light"] == 1).sum() >= 2)
    b_dark  = int((group["rating_dark"] == -1).sum() >= 2)
    return b_light, b_dark


def _type_from_binary(b_light, b_dark):
    if   b_light and not b_dark: return "LRC"
    elif not b_light and b_dark: return "DRC"
    elif b_light and b_dark:     return "BC"
    else:                         return "BA"


def compute_type_proportions(raw_df):
    prop_dict = {}

    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            sub_df = raw_df[(raw_df["obje"] == obje) & (raw_df["hue"] == hue)]
            arr = np.zeros((len(ALPHA_LEVELS), len(TYPE_ORDER)))

            for i, alpha in enumerate(ALPHA_LEVELS):
                level_df = sub_df[sub_df["alpha"] == alpha]
                participants = level_df.groupby("participant")
                total = len(participants)
                if total == 0:
                    continue
                type_counts = Counter(
                    _type_from_binary(*_binarize_group(grp))
                    for _, grp in participants
                )
                for j, t in enumerate(TYPE_ORDER):
                    arr[i, j] = type_counts[t] / total

            prop_dict[(obje, hue)] = arr

    return prop_dict


def type_colors(hue):
    theta = hue / 180 * np.pi
    lrc = Luv2RGB([65,  40 * np.cos(theta),  40 * np.sin(theta)])
    drc = Luv2RGB([45, -40 * np.cos(theta), -40 * np.sin(theta)])
    return [
        drc,
        (0.55, 0.55, 0.55),
        (0.15, 0.15, 0.15),
        lrc,
    ]


def load_stimulus_images(obje, hue):
    images = []
    for alpha in ALPHA_LEVELS:
        path = os.path.join(STIMULUS_DIR, f"{obje}_hue+{hue}",
                            f"alpha_{alpha}.png")
        img = cv2.imread(path)
        if img is None:
            images.append(np.ones((100, 100, 3), dtype=np.uint8) * 200)
        else:
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return images


def plot_condition(ax_stim_list, ax_bar, prop_arr, images, hue,
                   show_legend=False, show_xlabel=True, show_xticklabels=True):
    colors = type_colors(hue)

    for ax, img in zip(ax_stim_list, images):
        ax.imshow(img)
        ax.axis("off")

    bottoms = np.zeros(len(ALPHA_LEVELS))
    for j, (ttype, color) in enumerate(zip(TYPE_ORDER, colors)):
        ax_bar.bar(
            range(len(ALPHA_LEVELS)), prop_arr[:, j],
            bottom=bottoms, color=color, width=0.7, alpha=0.92,
            label=TYPE_LABELS[ttype],
        )
        bottoms += prop_arr[:, j]

    ax_bar.set_xlim(-0.5, len(ALPHA_LEVELS) - 0.5)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_xticks(range(len(ALPHA_LEVELS)))
    if show_xticklabels:
        ax_bar.set_xticklabels(DISPLAY_LEVELS, fontsize=FS_TICK)
    else:
        ax_bar.set_xticklabels([])
    ax_bar.set_yticks([0, 0.5, 1.0])
    ax_bar.set_yticklabels(["0", ".5", "1"], fontsize=FS_TICK)
    ax_bar.grid(axis="y", alpha=0.4)

    if show_xlabel:
        ax_bar.set_xlabel("Chroma shift", fontsize=FS_LABEL*1.5)
    if show_legend:
        handles, labels = ax_bar.get_legend_handles_labels()
        ax_bar.legend(
            handles[::-1], labels[::-1],
            loc="upper left", fontsize=FS_LEGEND,
            framealpha=0.85, edgecolor="gray",
        )


HUE_MAP = {0: 0, 70: 72, 120: 119, 180: 180, 250: 253, 300: 299}

STIM_H   = 1.5
BAR_H    = 1.5
FIG_W    = 15
COND_H   = 3.5
LEG_W    = 0.16


def _add_figure_legend(fig, hue=250, anchor_x=None, y_center=0.5, fontsize=None):
    if anchor_x is None:
        anchor_x = 1.0 - LEG_W + 0.01
    if fontsize is None:
        fontsize = FS_LEGEND
    rep_colors = type_colors(hue)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.92)
        for c in rep_colors
    ]
    labels = [TYPE_LABELS[t] for t in TYPE_ORDER]
    fig.legend(
        handles[::-1], labels[::-1],
        loc="center left",
        bbox_to_anchor=(anchor_x, y_center),
        bbox_transform=fig.transFigure,
        fontsize=fontsize,
        framealpha=0.88,
        edgecolor="gray",
        title_fontsize=fontsize,
    )


def _draw_object_panel(fig, subplot_spec, obje, prop_dict,
                        show_legend=False, show_xlabel_last=True):
    n_hues = len(HUE_LIST)
    height_ratios = [STIM_H, BAR_H] * n_hues
    inner = gridspec.GridSpecFromSubplotSpec(
        n_hues * 2, 1,
        subplot_spec=subplot_spec,
        height_ratios=height_ratios,
        hspace=0.04,
    )

    hue_axes = []
    for idx, hue in enumerate(HUE_LIST):
        stim_row = idx * 2
        bar_row  = idx * 2 + 1

        images   = load_stimulus_images(obje, hue)
        prop_arr = prop_dict[(obje, hue)]

        stim_gs = gridspec.GridSpecFromSubplotSpec(
            1, 11,
            subplot_spec=inner[stim_row, 0],
            wspace=0.01,
        )
        ax_stims = [fig.add_subplot(stim_gs[0, i]) for i in range(11)]
        ax_bar   = fig.add_subplot(inner[bar_row, 0])

        is_last  = (idx == n_hues - 1)
        plot_condition(ax_stims, ax_bar, prop_arr, images, hue,
                       show_legend=False,
                       show_xlabel=(show_xlabel_last and is_last),
                       show_xticklabels=is_last)

        ax_bar.set_ylabel(f"{HUE_MAP[hue]}°\nProportion", fontsize=FS_LABEL)
        hue_axes.append((hue, ax_bar))

    return hue_axes


def make_condition_figures(prop_dict):
    print("Generating per-condition figures ...")
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            images   = load_stimulus_images(obje, hue)
            prop_arr = prop_dict[(obje, hue)]

            fig = plt.figure(figsize=(FIG_W, COND_H))
            gs  = gridspec.GridSpec(
                2, 11, figure=fig,
                height_ratios=[STIM_H, BAR_H],
                hspace=0.02, wspace=0.01,
                left=0.07, right=1 - LEG_W, top=0.88, bottom=0.17,
            )
            ax_stims = [fig.add_subplot(gs[0, i]) for i in range(11)]
            ax_bar   = fig.add_subplot(gs[1, :])

            plot_condition(ax_stims, ax_bar, prop_arr, images, hue,
                           show_legend=False, show_xlabel=True)
            ax_bar.set_ylabel("Proportion", fontsize=FS_LABEL)
            _add_figure_legend(fig, hue, )

            savefig(fig, SUBDIR, f"perceptual_type_{obje}_{hue}", dpi=150)
            plt.close(fig)
        print(f"  {obje} done")


def make_object_large_figures(prop_dict):
    print("Generating per-object large figures ...")
    for obje_idx, obje in enumerate(OBJE_LIST):
        fig_h = COND_H * len(HUE_LIST)
        fig = plt.figure(figsize=(FIG_W, fig_h))
        outer = gridspec.GridSpec(
            1, 1, figure=fig,
            left=0.09, right=1 - LEG_W, top=0.98, bottom=0.04,
        )
        _draw_object_panel(fig, outer[0, 0], obje, prop_dict,
                            show_legend=False, show_xlabel_last=True)
        _add_figure_legend(fig)
        fig.suptitle(OBJE_NAME_LIST[obje_idx],
                     fontsize=FS_TITLE + 2, x=(1 - LEG_W) / 2, y=1.0)
        savefig(fig, SUBDIR, f"perceptual_type_{obje}_large", dpi=150)
        plt.close(fig)
        print(f"  {obje} large figure saved")


def make_publication_figures(prop_dict):
    print("Generating publication figures ...")
    obje_titles = {o: n for o, n in zip(OBJE_LIST, OBJE_NAME_LIST)}

    fig_h = COND_H * len(HUE_LIST) * 2
    fig = plt.figure(figsize=(FIG_W * 2.1, fig_h))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.15, wspace=0.1,
        left=0.06, right=1 - LEG_W / 2, top=0.9, bottom=0.05,
    )

    layout_2x2 = [(0, 0, "dress"), (0, 1, "shoe"),
                  (1, 0, "plate"), (1, 1, "chair")]

    right_hue_axes = []
    for r, c, obje in layout_2x2:
        hue_axes = _draw_object_panel(fig, outer[r, c], obje, prop_dict,
                                       show_legend=False,
                                       show_xlabel_last=True)
        if c == 1:
            right_hue_axes.extend(hue_axes)

        ss = outer[r, c].get_position(fig)
        fig.text(
            (ss.x0 + ss.x1) / 2, ss.y1 + 0.005,
            obje_titles[obje],
            ha="center", va="bottom",
            fontsize=FS_TITLE*1.5, fontweight="bold",
            transform=fig.transFigure,
        )

    leg_x = 1 - LEG_W / 2
    for hue, ax_bar in right_hue_axes:
        pos = ax_bar.get_position()
        y_center = (pos.y0 + pos.y1) / 2
        _add_figure_legend(fig, hue=hue, anchor_x=leg_x, y_center=y_center,
                           fontsize=FS_LEGEND)
    savefig(fig, SUBDIR, "pub_realobjects", dpi=150)
    plt.close(fig)
    print("  Publication real-objects figure saved")

    fig2 = plt.figure(figsize=(FIG_W, COND_H * len(HUE_LIST)))
    outer2 = gridspec.GridSpec(
        1, 1, figure=fig2,
        left=0.09, right=1 - LEG_W, top=0.97, bottom=0.04,
    )

    right_hue_axes = []
    hue_axes = _draw_object_panel(fig2, outer2[0, 0], "control", prop_dict,
                show_legend=True, show_xlabel_last=True)
    right_hue_axes.extend(hue_axes)

    fig2.suptitle("Control",
                  fontsize=FS_TITLE*1.5, fontweight="bold",
                   x=(1 - LEG_W) / 2, y=1.0)
    for hue, ax_bar in right_hue_axes:
        pos = ax_bar.get_position()
        y_center = (pos.y0 + pos.y1) / 2
        _add_figure_legend(fig2, hue=hue, anchor_x=leg_x-0.06, y_center=y_center,
                           fontsize=FS_LEGEND)
    savefig(fig2, SUBDIR, "pub_control", dpi=150)
    plt.close(fig2)
    print("  Publication control figure saved")


def main():
    print("Loading raw response data ...")
    raw_df = load_raw_responses()
    print(f"  Loaded {len(raw_df)} trials from {len(SUB_LIST)} participants")

    print("Computing perceptual type proportions ...")
    prop_dict = compute_type_proportions(raw_df)

    make_publication_figures(prop_dict)
    print("\nAll done.")


if __name__ == "__main__":
    main()
