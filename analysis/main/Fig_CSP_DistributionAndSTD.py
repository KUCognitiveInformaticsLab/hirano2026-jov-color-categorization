"""Achromatic boundaries and their midpoints; between-observer SD (Figure 8).

Fits a logistic function (sklearn LogisticRegression, C = 1) to each participant x object x hue x target series
in measured C*_theta units and takes the 50 % point, limited to the presented range.
Writes data/main/derived/border_{light,dark}_dc.csv and slope_{light,dark}_dc.csv, which the other scripts read.
Figures: output/CSP_DistributionAndSTD/ (csp_std_polar = Figure 8).
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from config import (
    OBJE_LIST, HUE_LIST, SUB_LIST, OBJE_NAME_LIST,
    N_BOOTSTRAP, SAMPLE_SIZE, RANDOM_SEED, ALPHA_SCALE,
    BASE_DIR, DATA_DIR, LOGISTIC_DIR, STIMULUS_DIR,
    ensure_output_dirs, savefig, output_path,
    build_alpha_to_chroma_maps,
)

np.random.seed(RANDOM_SEED)


def _alpha_to_dc(alpha_val, obje, hue, target, maps):
    if np.isnan(alpha_val):
        return np.nan
    return float(maps[(obje, hue, target)](alpha_val))


def _load_trial_data(obje, hue, subject):
    path = glob.glob(f"{DATA_DIR}/{subject}*.csv")[0]
    df = pd.read_csv(path)
    mask = (df["obje"] == obje) & (df["hue"] == hue)
    mask &= df["Answer_light"].notna() & df["Answer_dark"].notna() & df["alpha"].notna()
    d = df[mask].copy()

    alpha_arr = d["alpha"].values.astype(float)
    rating_light = -d["Answer_light"].values
    rating_dark  = -d["Answer_dark"].values

    rating_light_01 = (rating_light == 1).astype(int)
    rating_dark_01  = (rating_dark != -1).astype(int)

    return alpha_arr, rating_light_01, rating_dark_01


def fit_psychometric_dc(obje, hue, subject, dc_maps):
    alpha_arr, rl01, rd01 = _load_trial_data(obje, hue, subject)

    dc_l = np.array([_alpha_to_dc(a, obje, hue, "lighter", dc_maps) for a in alpha_arr])
    dc_d = np.array([_alpha_to_dc(a, obje, hue, "darker",  dc_maps) for a in alpha_arr])

    valid_l = ~np.isnan(dc_l)
    valid_d = ~np.isnan(dc_d)

    dc_l_range = np.linspace(float(np.nanmin(dc_l)),
                             float(np.nanmax(dc_l)), 400)
    clf_l = LogisticRegression(C=1)
    fitted_l = len(np.unique(rl01[valid_l])) == 2
    if fitted_l:
        clf_l.fit(dc_l[valid_l].reshape(-1, 1), rl01[valid_l])
        prob_l_curve = clf_l.predict_proba(dc_l_range.reshape(-1, 1))[:, 1]
        bl_dc   = float(-clf_l.intercept_[0] / clf_l.coef_[0][0])
        slope_l = float(clf_l.coef_[0][0])
    else:
        only_class = int(np.unique(rl01[valid_l])[0])
        if only_class == 0:
            bl_dc = float(np.nanmax(dc_l))
        else:
            bl_dc = float(np.nanmin(dc_l))
        slope_l = np.nan
        prob_l_curve = np.full_like(dc_l_range, float(only_class))

    if bl_dc > np.nanmax(dc_l):
        bl_dc = np.nanmax(dc_l)
    if bl_dc < np.nanmin(dc_l):
        bl_dc = np.nanmin(dc_l)

    dc_d_range = np.linspace(float(np.nanmin(dc_d)) - 1,
                             float(np.nanmax(dc_d)) + 1, 400)
    clf_d = LogisticRegression(C=1)
    fitted_d = len(np.unique(rd01[valid_d])) == 2
    if fitted_d:
        clf_d.fit(dc_d[valid_d].reshape(-1, 1), rd01[valid_d])
        prob_d_curve = clf_d.predict_proba(dc_d_range.reshape(-1, 1))[:, 1]
        bd_dc   = float(-clf_d.intercept_[0] / clf_d.coef_[0][0])
        slope_d = float(clf_d.coef_[0][0])
    else:
        only_class = int(np.unique(rd01[valid_d])[0])
        if only_class == 0:
            bd_dc  = float(np.nanmax(dc_d))
        else:
            bd_dc  = float(np.nanmin(dc_d))
        slope_d = np.nan
        prob_d_curve = np.full_like(dc_d_range, float(only_class))

    if bd_dc > np.nanmax(dc_d):
        bd_dc = np.nanmax(dc_d)
    if bd_dc < np.nanmin(dc_d):
        bd_dc = np.nanmin(dc_d)

    unique_alphas = sorted(np.unique(alpha_arr))
    obs_l, obs_d = [], []
    for a in unique_alphas:
        mask = alpha_arr == a
        dc_l_val = _alpha_to_dc(a, obje, hue, "lighter", dc_maps)
        dc_d_val = _alpha_to_dc(a, obje, hue, "darker",  dc_maps)
        obs_l.append((dc_l_val, float(rl01[mask].mean())))
        obs_d.append((dc_d_val, float(rd01[mask].mean())))

    plot_data = dict(
        dc_l_range=dc_l_range, prob_l_curve=prob_l_curve,
        dc_d_range=dc_d_range, prob_d_curve=prob_d_curve,
        obs_l=obs_l, obs_d=obs_d,
        fitted_l=fitted_l, fitted_d=fitted_d,
    )
    return bl_dc, bd_dc, slope_l, slope_d, plot_data


C_L = "C1"
C_D = "C0"


def plot_psychometric_panel(ax, target, threshold, plot_data, subject_label=""):
    if target == "lighter":
        color      = C_L
        obs        = plot_data["obs_l"]
        x_range    = plot_data["dc_l_range"]
        prob_curve = plot_data["prob_l_curve"]
        xlabel     = r"$\Delta C^*$ (lighter target)"
        ylabel     = "Prob"
    else:
        color      = C_D
        obs        = plot_data["obs_d"]
        x_range    = plot_data["dc_d_range"]
        prob_curve = plot_data["prob_d_curve"]
        xlabel     = r"$\Delta C^*$ (darker target)"
        ylabel     = "Prob"

    xvals = [pt[0] for pt in obs]
    yvals = [pt[1] for pt in obs]

    x_all_min = min(float(np.min(x_range)), min(xvals))
    x_all_max = max(float(np.max(x_range)), max(xvals))
    tick_min = int(np.floor(x_all_min / 5) * 5)
    tick_max = int(np.ceil(x_all_max / 5) * 5)
    xticks = np.arange(tick_min, tick_max + 1, 5)

    ax.scatter(xvals, yvals, color=color, zorder=10, s=60, marker="o", label="observed")
    ax.plot(x_range, prob_curve, color=color, lw=2.5, label="logistic fit")

    ax.axhline(0.5, color="gray", lw=0.8, linestyle=":", zorder=1)

    ax.axvline(threshold, color=color, lw=3, linestyle="--", zorder=5,
               label=f"threshold")

    ax.axvline(0, color="black", lw=3, alpha=0.55, zorder=3)

    ax.set_xticks(xticks)
    ax.grid(True, which="major", alpha=0.2, zorder=0)

    ax.set_xlim(x_all_min - 1, x_all_max + 1)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(xlabel, fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=20)
    ax.legend(fontsize=20, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ensure_output_dirs()

    print("Building alpha → ΔC* maps ...")
    dc_maps = build_alpha_to_chroma_maps()

    print("Step 1: Fitting logistic regressions in ΔC* space ...")
    bl_dc_dict, bd_dc_dict = {}, {}
    sl_dc_dict, sd_dc_dict = {}, {}

    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            bl_list, bd_list, sl_list, sd_list = [], [], [], []
            for sub in SUB_LIST:
                bl, bd, sl, sd, _ = fit_psychometric_dc(obje, hue, sub, dc_maps)
                bl_list.append(bl)
                bd_list.append(bd)
                sl_list.append(sl)
                sd_list.append(sd)
            key = f"{obje}_{hue}"
            bl_dc_dict[key] = bl_list
            bd_dc_dict[key] = bd_list
            sl_dc_dict[key] = sl_list
            sd_dc_dict[key] = sd_list
        print(f"  {obje} done")

    border_light_dc_df = pd.DataFrame(bl_dc_dict, index=SUB_LIST)
    border_dark_dc_df  = pd.DataFrame(bd_dc_dict, index=SUB_LIST)
    slope_light_dc_df  = pd.DataFrame(sl_dc_dict, index=SUB_LIST)
    slope_dark_dc_df   = pd.DataFrame(sd_dc_dict, index=SUB_LIST)

    os.makedirs(LOGISTIC_DIR, exist_ok=True)
    border_light_dc_df.to_csv(f"{LOGISTIC_DIR}/border_light_dc.csv")
    border_dark_dc_df.to_csv(f"{LOGISTIC_DIR}/border_dark_dc.csv")
    slope_light_dc_df.to_csv(f"{LOGISTIC_DIR}/slope_light_dc.csv")
    slope_dark_dc_df.to_csv(f"{LOGISTIC_DIR}/slope_dark_dc.csv")
    print(f"  Saved ΔC* border/slope CSVs to {LOGISTIC_DIR}/")

    cs_dict_dc = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            for sub in SUB_LIST:
                bl = border_light_dc_df.at[sub, f"{obje}_{hue}"]
                bd = border_dark_dc_df.at[sub,  f"{obje}_{hue}"]
                cs_dict_dc[f"{obje}_{hue}_{sub}"] = (bl + bd) / 2

    print("Step 2: psychometric functions of the example participants ...")
    EXAMPLE_SUBS = ["Sub107", "Sub120"]
    obje_ex, hue_ex = "dress", 250

    for sub in EXAMPLE_SUBS:
        bl, bd, _, _, plot_data = fit_psychometric_dc(obje_ex, hue_ex, sub, dc_maps)

        for target, threshold in [("lighter", bl), ("darker", bd)]:
            fig, ax = plt.subplots(figsize=(16, 3))
            fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.22)
            plot_psychometric_panel(ax, target, threshold, plot_data,
                                    subject_label=sub)
            savefig(fig, "CSP_DistributionAndSTD",
                    f"psychometric_{target}_{sub}_{obje_ex}_{hue_ex}")
            plt.close(fig)

    fig_strip, axes = plt.subplots(1, 5, figsize=(10, 2))
    for i, alpha_val in enumerate([-20, -10, 0, 10, 20]):
        image_path = f"{STIMULUS_DIR}/{obje_ex}_hue+{hue_ex}/alpha_{alpha_val}.png"
        import cv2
        img = cv2.imread(image_path)
        if img is not None:
            img_rgb = img[:, :, [2, 1, 0]]
            axes[i].imshow(img_rgb)
        axes[i].set_title(f"cs = {alpha_val // ALPHA_SCALE}", fontsize=18)
        axes[i].axis("off")
    savefig(fig_strip, "CSP_DistributionAndSTD", "stimulus_strip")
    plt.close(fig_strip)

    print("Step 3: boundary distributions per object (ΔC*) ...")
    all_dc_vals = [v for v in cs_dict_dc.values() if not np.isnan(v)]
    dc_xmin = min(all_dc_vals) - 3
    dc_xmax = max(all_dc_vals) + 3

    for obje in OBJE_LIST:
        fig = plt.figure(figsize=(7, 3))
        for i, sub in enumerate(SUB_LIST):
            cs_list = [cs_dict_dc[f"{obje}_{hue}_{sub}"]
                       for hue in HUE_LIST + HUE_LIST[:1]]
            plt.plot(cs_list, 6 - np.arange(7), c=f"C{i}", alpha=0.6, lw=1.5)

        mean_list, std_list = [], []
        for hue in HUE_LIST + HUE_LIST[:1]:
            vals = [cs_dict_dc[f"{obje}_{hue}_{sub}"] for sub in SUB_LIST]
            vals = [v for v in vals if not np.isnan(v)]
            mean_list.append(np.mean(vals))
            std_list.append(np.std(vals))

        plt.scatter(mean_list, 6 - np.arange(7),
                    color="black", alpha=0.75, label="Mean", zorder=1000)
        plt.scatter(np.array(mean_list) - np.array(std_list), 6 - np.arange(7),
                    color="black", s=10, alpha=0.75, label="±1 SD", zorder=1000)
        plt.scatter(np.array(mean_list) + np.array(std_list), 6 - np.arange(7),
                    color="black", s=10, alpha=0.75, zorder=100)
        plt.hlines(y=6 - np.arange(7),
                   xmin=np.array(mean_list) - np.array(std_list),
                   xmax=np.array(mean_list) + np.array(std_list),
                   color="gray", lw=1, alpha=0.5, zorder=1000)
        plt.axvline(x=0, color="gray", linestyle="--", alpha=0.4, lw=1)
        plt.xlabel(r"$\Delta C^*$ (Color Switching Point)", fontsize=16)
        plt.ylabel("Hue", fontsize=25)
        plt.xlim([dc_xmin, dc_xmax])
        HUE_LABELS = [0, 72, 119, 180, 253, 299]
        plt.yticks([6, 5, 4, 3, 2, 1, 0],
                   [f"{h}°" for h in HUE_LABELS] + [f"{HUE_LABELS[0]}°"], fontsize=12)
        plt.legend(loc="upper left", fontsize=13)
        import pylab
        pylab.box(False)
        plt.grid(alpha=0.3, zorder=1)
        savefig(fig, "CSP_DistributionAndSTD", f"csp_distribution_{obje}")
        plt.close(fig)

    print("Step 4: Figure 8, bootstrap SD polar plot (ΔC*) ...")
    sampled_sub_list = [np.random.choice(SUB_LIST, SAMPLE_SIZE, replace=True)
                        for _ in range(N_BOOTSTRAP)]

    CS_border_std_dict = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            boot_stds = []
            for sampled in sampled_sub_list:
                vals = [cs_dict_dc[f"{obje}_{hue}_{s}"] for s in sampled]
                vals = [v for v in vals if not np.isnan(v)]
                boot_stds.append(np.std(vals))
            CS_border_std_dict[f"{obje}_{hue}"] = np.array(boot_stds)

    fig = plt.figure(figsize=(8, 4))
    ax = plt.subplot(111, projection="polar")
    color_list = ["C0", "C1", "C2", "C3", "C4"]
    std_all = {}

    for idx, obje in enumerate(OBJE_LIST):
        std_list, theta_list = [], []
        std_lower_list, std_higher_list = [], []
        for hue in HUE_LIST + HUE_LIST[:1]:
            vals = [cs_dict_dc[f"{obje}_{hue}_{sub}"] for sub in SUB_LIST]
            vals = [v for v in vals if not np.isnan(v)]
            std_list.append(np.std(vals, ddof=1))
            theta_list.append(hue / 180 * np.pi)
            std_lower_list.append(
                np.percentile(CS_border_std_dict[f"{obje}_{hue}"], 2.5))
            std_higher_list.append(
                np.percentile(CS_border_std_dict[f"{obje}_{hue}"], 97.5))
        std_all[obje] = np.array(std_list[:-1])
        ax.plot(theta_list, std_list, label=OBJE_NAME_LIST[idx], c=color_list[idx])
        ax.fill_between(theta_list, std_lower_list, std_higher_list, alpha=0.2)

    ax.set_ylim([0, 15])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_yticklabels(["0", "5", "10", "15"])
    ax.set_xticks(np.array(HUE_LIST) / 180 * np.pi)
    ax.legend(fontsize=15, bbox_to_anchor=(1.0, 0.5))
    savefig(fig, "CSP_DistributionAndSTD", "csp_std_polar")
    plt.close(fig)

    print("Step 5: 1D CSP plot for two example subjects ...")

    ALPHA_VALUES = list(range(-25, 26, 5))

    avg_dc_at_shift = []
    for alpha_val in ALPHA_VALUES:
        dc_l = _alpha_to_dc(alpha_val, obje_ex, hue_ex, "lighter", dc_maps)
        dc_d = _alpha_to_dc(alpha_val, obje_ex, hue_ex, "darker",  dc_maps)
        shift_label = alpha_val // ALPHA_SCALE
        avg_dc_at_shift.append((shift_label, (dc_l + dc_d) / 2))

    csp_A = cs_dict_dc[f"{obje_ex}_{hue_ex}_{EXAMPLE_SUBS[0]}"]
    csp_B = cs_dict_dc[f"{obje_ex}_{hue_ex}_{EXAMPLE_SUBS[1]}"]

    x_vals = [dc for _, dc in avg_dc_at_shift]
    x_min, x_max = min(x_vals) - 3, max(x_vals) + 3

    fig, ax = plt.subplots(figsize=(10, 2.0))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.75, bottom=0.15)

    ax.axhline(0, color="black", lw=1.5, zorder=1)

    for shift_label, dc_val in avg_dc_at_shift:
        ax.plot([dc_val, dc_val], [0.0, 0.10], color="gray", lw=1.2, zorder=2)
        ax.text(dc_val, 0.13, str(shift_label),
                ha="center", va="bottom", fontsize=9, color="gray")

    for csp in [csp_A, csp_B]:
        ax.scatter([csp], [0], color="red", s=160, zorder=10)

    tick_step = 10
    xticks = np.arange(
        int(np.floor(x_min / tick_step) * tick_step),
        int(np.ceil(x_max / tick_step) * tick_step) + 1,
        tick_step,
    )
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks], fontsize=10)
    ax.set_xlabel(r"$\Delta C^*$ (Color Switching Point)", fontsize=11, labelpad=20)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.35, 0.35)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))

    savefig(fig, "CSP_DistributionAndSTD", "csp_onedim_example")
    plt.close(fig)
    print(f"  Sub107 midpoint = {csp_A:.1f} ΔC*,  Sub120 midpoint = {csp_B:.1f} ΔC*")

    print("\n=== CSP SD Summary (ΔC* units, from ΔC*-space fit) ===")
    for obje in OBJE_LIST:
        mean_sd = std_all[obje].mean()
        mean_var = (std_all[obje] ** 2).mean()
        print(f"  {obje:8s}  mean SD = {mean_sd:.3f} ΔC*   mean var = {mean_var:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
