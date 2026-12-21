"""Plots a stimulus image next to the u*v* distribution of its pixels and the mean of each target.
Usage: python distribution_checker.py [--obje dress] [--hue 250] [--alpha -15 0 15] [--compare-original]
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import colour

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "images")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "distribution_check_output")


OBJECT_LIST = ["dress", "shoe", "plate", "chair"]
HUE_LIST = [0, 70, 120, 180, 250, 300]


def mean_luv_calc(image_rgb, width, height, x1, y1, r1):
    size_ratio = image_rgb.shape[0] / height
    patch_x = round((width / 2 + x1) * size_ratio)
    patch_y = round((height / 2 - y1) * size_ratio)
    patch_r = r1 * size_ratio / 2

    map_x, map_y = np.meshgrid(np.arange(image_rgb.shape[1]), np.arange(image_rgb.shape[0]))
    map_x = map_x - patch_x
    map_y = map_y - patch_y
    mask_r = (map_x ** 2 + map_y ** 2 <= patch_r ** 2).astype(int)

    masked = image_rgb * mask_r[:, :, np.newaxis]
    flat = masked.reshape([-1, 3])
    filtered = flat[np.sum(flat, axis=1) != 0]

    sRGB = filtered.astype("float") / 255
    XYZ = colour.sRGB_to_XYZ(sRGB)
    Luv = colour.XYZ_to_Luv(XYZ)
    return np.round(Luv.mean(axis=0))


def draw_circle(image_rgb, width, height, x1, y1, r1):
    size_ratio = image_rgb.shape[0] / height
    patch_x = round((width / 2 + x1) * size_ratio)
    patch_y = round((height / 2 - y1) * size_ratio)
    patch_r = r1 * size_ratio / 2

    map_x, map_y = np.meshgrid(np.arange(image_rgb.shape[1]), np.arange(image_rgb.shape[0]))
    map_x = map_x - patch_x
    map_y = map_y - patch_y
    map_r = map_x ** 2 + map_y ** 2
    mask = (map_r >= patch_r ** 2) | (map_r <= (patch_r * 0.92) ** 2)

    return image_rgb * mask[:, :, np.newaxis]


def Luv2RGB(Luv):
    XYZ = colour.Luv_to_XYZ(Luv)
    sRGB = colour.XYZ_to_sRGB(XYZ)
    return np.clip(sRGB, 0, 1)


def compute_daylight_locus():
    def f(t):
        return t ** (1 / 3) if t > 0.008856 else ((29 / 3) ** 3 * t + 16) / 116

    temperature = np.arange(4000, 25001)
    u_list, v_list = [], []

    for T in temperature:
        if T <= 7000:
            x_d = 0.244063 + 0.09911e3 / T + 2.9678e6 / T ** 2 - 4.6070e9 / T ** 3
        else:
            x_d = 0.237040 + 0.24748e3 / T + 1.9018e6 / T ** 2 - 2.0064e9 / T ** 3
        y_d = -3.000 * x_d ** 2 + 2.870 * x_d - 0.275
        z_d = 1 - x_d - y_d

        L_d = 116 * f(y_d) - 16
        u_prime = (4 * x_d) / (x_d + 15 * y_d + 3 * z_d)
        v_prime = (9 * y_d) / (x_d + 15 * y_d + 3 * z_d)

        u_d = 13 * L_d * (u_prime - 0.19783000664283)
        v_d = 13 * L_d * (v_prime - 0.46831999493879)

        u_list.append(u_d)
        v_list.append(v_d)

    return np.array(u_list), np.array(v_list)


QUASI_ORIGINAL = {
    "dress": {"hue": 250, "shift": 10},
    "shoe":  {"hue": 180, "shift": 15},
}


def plot_distribution(ax_img, ax_scatter, image_rgb, row, title,
                      daylight_u, daylight_v, hue_angle=None):
    img_circle = draw_circle(image_rgb, row.width, row.height,
                             row.x_L, row.y_L, row.r_L)
    img_circle = draw_circle(img_circle, row.width, row.height,
                             row.x_D, row.y_D, row.r_D)
    mean_L = mean_luv_calc(image_rgb, row.width, row.height,
                           row.x_L, row.y_L, row.r_L)
    mean_D = mean_luv_calc(image_rgb, row.width, row.height,
                           row.x_D, row.y_D, row.r_D)

    ax_img.imshow(img_circle)
    ax_img.axis("off")
    ax_img.set_title(title, fontsize=12, fontweight="bold")

    flat = image_rgb.reshape([-1, 3])
    flat = flat[np.sum(flat, axis=1) >= 100]
    sRGB = flat.astype("float") / 255
    XYZ = colour.sRGB_to_XYZ(sRGB)
    Luv = colour.XYZ_to_Luv(XYZ)

    C_L = np.sqrt(mean_L[1] ** 2 + mean_L[2] ** 2)
    h_L = np.degrees(np.arctan2(mean_L[2], mean_L[1])) % 360
    C_D = np.sqrt(mean_D[1] ** 2 + mean_D[2] ** 2)
    h_D = np.degrees(np.arctan2(mean_D[2], mean_D[1])) % 360

    ax_scatter.scatter(Luv[:, 1], Luv[:, 2], s=5, color=sRGB, alpha=0.1)
    ax_scatter.scatter(mean_L[1], mean_L[2], s=200, facecolor=Luv2RGB(mean_L),
                       linewidth=2, edgecolor="black", zorder=100,
                       label="Lighter target")
    ax_scatter.scatter(mean_D[1], mean_D[2], s=200, facecolor=Luv2RGB(mean_D),
                       linewidth=2, edgecolor="black", zorder=100,
                       label="Darker target")
    if hue_angle is not None:
        theta = np.radians(hue_angle)
        line_len = 55
        ax_scatter.plot([0, line_len * np.cos(theta)],
                        [0, line_len * np.sin(theta)],
                        lw=1.5, color="gray", ls="--",
                        label=f"Hue axis {hue_angle:.0f}\u00b0", alpha=0.8)
    else:
        ax_scatter.plot(daylight_u, daylight_v, lw=1.5,
                        label="Daylight locus", alpha=0.7)
    ax_scatter.axhline(0, color="black", ls="--", lw=0.5)
    ax_scatter.axvline(0, color="black", ls="--", lw=0.5)
    ax_scatter.set_xlim([-55, 55])
    ax_scatter.set_ylim([-55, 55])
    ax_scatter.set_xlabel("CIE u*", fontsize=13)
    ax_scatter.set_ylabel("CIE v*", fontsize=13)
    ax_scatter.legend(fontsize=9, loc="upper right")

    info_L = f"L*={mean_L[0]:.1f}, C*={C_L:.1f}, h={h_L:.1f}\u00b0"
    info_D = f"L*={mean_D[0]:.1f}, C*={C_D:.1f}, h={h_D:.1f}\u00b0"
    ax_scatter.annotate(info_L, xy=(mean_L[1], mean_L[2]),
                        xytext=(10, 10), textcoords="offset points",
                        fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec="gray", alpha=0.8),
                        zorder=101)
    ax_scatter.annotate(info_D, xy=(mean_D[1], mean_D[2]),
                        xytext=(10, -15), textcoords="offset points",
                        fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec="gray", alpha=0.8),
                        zorder=101)

    return mean_L, mean_D


def generate_comparison(obje, data_df, daylight_u, daylight_v):
    cfg = QUASI_ORIGINAL[obje]
    hue, shift = cfg["hue"], cfg["shift"]
    row = data_df[data_df["obje"] == obje].iloc[0]

    orig_path = os.path.join(IMAGE_DIR, f"The_{obje}.png")
    stim_path = os.path.join(IMAGE_DIR, f"{obje}_hue+{hue}",
                             f"alpha_{shift}.png")
    orig_rgb = cv2.cvtColor(cv2.imread(orig_path), cv2.COLOR_BGR2RGB)
    stim_rgb = cv2.cvtColor(cv2.imread(stim_path), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.subplots_adjust(hspace=0.25, wspace=0.25)

    plot_distribution(axes[0, 0], axes[0, 1], orig_rgb, row,
                      f"Original {obje}",
                      daylight_u, daylight_v, hue_angle=hue)
    plot_distribution(axes[1, 0], axes[1, 1], stim_rgb, row,
                      f"Quasi-original {obje} (hue={hue}\u00b0, "
                      f"chroma shift={shift:+d})",
                      daylight_u, daylight_v, hue_angle=hue)

    fname = f"dist_quasi_original_{obje}_hue{hue}_shift{shift}"
    out_path = os.path.join(OUTPUT_DIR, f"{fname}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}.png")


def generate_original_only(obje, data_df, daylight_u, daylight_v):
    row = data_df[data_df["obje"] == obje].iloc[0]
    orig_path = os.path.join(IMAGE_DIR, f"The_{obje}.png")
    orig_rgb = cv2.cvtColor(cv2.imread(orig_path), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    hue = QUASI_ORIGINAL[obje]["hue"]
    plot_distribution(axes[0], axes[1], orig_rgb, row,
                      f"Original {obje}",
                      daylight_u, daylight_v, hue_angle=hue)
    plt.tight_layout()
    fname = f"dist_original_{obje}"
    fig.savefig(os.path.join(OUTPUT_DIR, f"{fname}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}.png")


def main():
    parser = argparse.ArgumentParser(description="Stimulus distribution checker")
    parser.add_argument("--obje", nargs="+", default=OBJECT_LIST)
    parser.add_argument("--hue", nargs="+", type=int, default=HUE_LIST)
    parser.add_argument("--alpha", nargs="+", type=int, default=[0])
    parser.add_argument("--compare-original", action="store_true",
                        help="Generate quasi-original vs original comparison")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    position_csv = os.path.join(os.path.dirname(os.path.dirname(SCRIPT_DIR)), "experiment", "object_position_setting.csv")
    data_df = pd.read_csv(position_csv)

    daylight_u, daylight_v = compute_daylight_locus()

    if args.compare_original:
        print("=== Quasi-Original Comparison ===")
        for obje in QUASI_ORIGINAL:
            generate_original_only(obje, data_df, daylight_u, daylight_v)
            generate_comparison(obje, data_df, daylight_u, daylight_v)
        print("Done.")
        return

    print("=== Distribution Checker ===")
    print(f"  Objects: {args.obje}")
    print(f"  Hues:    {args.hue}")
    print(f"  Shifts:  {args.alpha}")
    print()

    for obje in args.obje:
        for hue in args.hue:
            for alpha in args.alpha:
                image_path = os.path.join(IMAGE_DIR, f"{obje}_hue+{hue}", f"alpha_{alpha}.png")
                if not os.path.exists(image_path):
                    print(f"  Skip (not found): {image_path}")
                    continue

                image = cv2.imread(image_path)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                df = data_df[data_df["obje"] == obje]
                row = df.iloc[0]

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                title = f"{obje} hue={hue} chroma shift={alpha:+d}"
                mean_L, mean_D = plot_distribution(
                    axes[0], axes[1], image_rgb, row, title,
                    daylight_u, daylight_v)

                plt.tight_layout()
                fname = f"dist_{obje}_hue{hue}_shift{alpha}"
                fig.savefig(os.path.join(OUTPUT_DIR, f"{fname}.png"), dpi=150, bbox_inches="tight")
                plt.close(fig)

                print(f"  {obje} hue={hue} shift={alpha:+d}: "
                      f"L_light={mean_L[0]:.0f}, L_dark={mean_D[0]:.0f}, "
                      f"sat_light={(mean_L[1]**2+mean_L[2]**2)**0.5:.1f}, "
                      f"sat_dark={(mean_D[1]**2+mean_D[2]**2)**0.5:.1f}")

    print("Done.")


if __name__ == "__main__":
    main()
