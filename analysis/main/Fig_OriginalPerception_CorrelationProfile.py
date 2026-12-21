"""Figure B.2: Spearman rho between the reported original color type and the mean response, as a function of
chroma shift (original hue axis) and of hue axis (quasi-original chroma shift), with the control for comparison.
Output: output/OriginalPerception_CorrelationProfile/ (figure and the two profile tables)
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from scipy import stats

from config import (
    HUE_LIST, SUB_LIST, RANDOM_SEED, ALPHA_SCALE,
    ensure_output_dirs, output_path, savefig,
)

np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR, PARTICIPANTS_CSV
OUT_SUBDIR = "OriginalPerception_CorrelationProfile"

ALPHA_LIST = [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25]
N_BOOT = 2000

QUASI_ALPHA = {"dress": 10, "shoe": 15}
QUASI_HUE   = {"dress": 250, "shoe": 180}

HUE_MEASURED = {0: "0°", 70: "72°", 120: "119°", 180: "180°", 250: "253°", 300: "299°"}

HUE_ANGLE_DEG = {0: 0.0, 70: 72.0, 120: 119.0, 180: 180.0, 250: 253.0, 300: 299.0}

DRESS_ORD = {"WG": 0, "BK": 1}
SHOE_ORD  = {"WP": 0, "TG": 1}

OBJE_COLOR = {"dress": "#3366CC", "shoe": "#44AA99"}
CTRL_COLOR = "gray"


def load_sub_feature():
    sf = pd.read_csv(PARTICIPANTS_CSV)
    sf = sf[sf["SubID"].isin(SUB_LIST)].set_index("SubID")
    return sf


def load_all_trials():
    frames = []
    for sub in SUB_LIST:
        path = glob.glob(f"{DATA_DIR}/{sub}*.csv")[0]
        df = pd.read_csv(path)
        df["SubID"] = sub
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def compute_mean_scores(trials_df, obje, hue):
    sub_df = trials_df[(trials_df["obje"] == obje) & (trials_df["hue"] == hue)]
    scores = {}
    for alpha in ALPHA_LIST:
        combined = []
        for sub in SUB_LIST:
            rows = sub_df[(sub_df["SubID"] == sub) & (sub_df["alpha"] == alpha)]
            light_score = (-rows["Answer_light"].dropna()).mean()
            dark_score  = (-rows["Answer_dark"].dropna()).mean()
            combined.append((light_score + dark_score) / 2)
        scores[alpha] = np.array(combined)
    return scores


def spearman_bootstrap(scores, ordinal_vals, n_boot=N_BOOT):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, p = stats.spearmanr(ordinal_vals, scores)
    if np.isnan(rho):
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(scores)
    boot_rhos = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r, _ = stats.spearmanr(np.array(ordinal_vals)[idx],
                                   np.array(scores)[idx])
        if not np.isnan(r):
            boot_rhos.append(r)
    boot_rhos = np.array(boot_rhos)
    if len(boot_rhos) == 0:
        return rho, p, np.nan, np.nan
    return rho, p, np.percentile(boot_rhos, 2.5), np.percentile(boot_rhos, 97.5)


def chroma_shift_profile(trials_df, obje, hue, ordinal_vals, mask=None):
    scores_dict = compute_mean_scores(trials_df, obje, hue)
    rows = []
    for alpha in ALPHA_LIST:
        sc = scores_dict[alpha]
        ov = ordinal_vals
        if mask is not None:
            sc = sc[mask]
            ov = ov[mask]
        rho, p, ci_lo, ci_hi = spearman_bootstrap(sc, ov)
        rows.append({"chroma_shift": alpha, "rho": rho, "p": p,
                     "ci_low": ci_lo, "ci_high": ci_hi})
    return pd.DataFrame(rows)


def hue_rotation_profile(trials_df, obje, quasi_alpha, ordinal_vals, mask=None):
    rows = []
    for hue in HUE_LIST:
        scores_dict = compute_mean_scores(trials_df, obje, hue)
        sc = scores_dict[quasi_alpha]
        ov = ordinal_vals
        if mask is not None:
            sc = sc[mask]
            ov = ov[mask]
        rho, p, ci_lo, ci_hi = spearman_bootstrap(sc, ov)
        rows.append({"hue_nominal": hue, "rho": rho, "p": p,
                     "ci_low": ci_lo, "ci_high": ci_hi})
    return pd.DataFrame(rows)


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


BAR_H = 0.020
BAR_GAP = 0.014


def add_hue_bar_x(fig, ax, chroma=78.0, L=60.0):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - BAR_GAP - BAR_H, pos.width, BAR_H])
    x0, x1 = ax.get_xlim()
    lo, hi = min(x0, x1), max(x0, x1)
    th = np.linspace(lo, hi, 721)
    rgb = luv_to_srgb(np.full_like(th, L),
                      chroma * np.cos(np.deg2rad(th % 360)), chroma * np.sin(np.deg2rad(th % 360)))
    cax.imshow(rgb.reshape(1, -1, 3), origin="lower", aspect="auto", extent=[lo, hi, 0, 1])
    cax.set_xlim(x0, x1); cax.set_ylim(0, 1)
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(.4); s.set_color("0.6")
    for xt in ax.get_xticks():
        if lo <= xt <= hi:
            cax.plot([xt, xt], [0, 1], color="white", lw=1.3, zorder=5, solid_capstyle="butt",
                      path_effects=[pe.withStroke(linewidth=2.6, foreground="black")])
    pad_pt = (BAR_H + BAR_GAP + 0.010) * fig.get_size_inches()[1] * 72
    ax.tick_params(axis="x", pad=pad_pt, length=0)
    ax.xaxis.labelpad = pad_pt + 8
    return cax


def interp_nan(series):
    s = series.copy().astype(float)
    nan_mask = s.isna()
    if nan_mask.any():
        idx = np.arange(len(s))
        s[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], s[~nan_mask])
    return s.values, nan_mask.values


def plot_chroma_shift_profile(ax, prof_obje, prof_ctrl, quasi_alpha,
                               title, obje_color, note=None):
    alphas = prof_obje["chroma_shift"].values

    rho_obj, nan_obj   = interp_nan(prof_obje["rho"])
    ax.plot(alphas, rho_obj, "-", color=obje_color, lw=2, zorder=10)
    ax.scatter(alphas[~nan_obj], rho_obj[~nan_obj],
               color=obje_color, s=22, zorder=11, label="Object")

    rho_ctrl, nan_ctrl = interp_nan(prof_ctrl["rho"])
    ax.plot(alphas, rho_ctrl, "--", color=CTRL_COLOR, lw=1.5, zorder=8)
    ax.scatter(alphas[~nan_ctrl], rho_ctrl[~nan_ctrl],
               color=CTRL_COLOR, marker="s", s=14, zorder=9, label="Control")

    quasi_label = quasi_alpha // ALPHA_SCALE
    ax.axvline(quasi_alpha, color="red", ls="--", lw=1.2, alpha=0.7,
               label=f"Quasi-original ({quasi_label:+d})")
    idx = ALPHA_LIST.index(quasi_alpha)
    ax.scatter([quasi_alpha], [prof_obje["rho"].iloc[idx]],
               color="red", s=110, marker="*", zorder=20,
               edgecolors="black", linewidths=0.5)

    ax.axhline(0, color="black", ls="-", lw=0.5, alpha=0.4)
    ax.set_xlabel("Chroma shift", fontsize=16)
    ax.set_ylabel("Spearman ρ", fontsize=16)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xticks(ALPHA_LIST)
    ax.set_xticklabels([str(a // ALPHA_SCALE) for a in ALPHA_LIST], fontsize=12)
    ax.legend(fontsize=12, loc="upper left")
    ax.grid(axis="y", alpha=0.3)


def plot_hue_rotation_profile(ax, prof_obje, prof_ctrl, original_hue,
                               quasi_alpha, title, obje_color, note=None):
    x = np.array([HUE_ANGLE_DEG[h] for h in HUE_LIST])
    xlabels = [HUE_MEASURED[h] for h in HUE_LIST]
    orig_idx = HUE_LIST.index(original_hue)
    orig_x = HUE_ANGLE_DEG[original_hue]
    quasi_label = quasi_alpha // ALPHA_SCALE

    rho_obj  = prof_obje["rho"].values
    rho_ctrl = prof_ctrl["rho"].values

    ax.plot(x, rho_obj, "-", color=obje_color, lw=2, zorder=10)
    ax.scatter(x, rho_obj, color=obje_color, s=40, zorder=11, label="Object")

    ax.plot(x, rho_ctrl, "--", color=CTRL_COLOR, lw=1.5, zorder=8)
    ax.scatter(x, rho_ctrl, color=CTRL_COLOR, marker="s", s=20, zorder=9,
               label="Control")

    ax.axvline(orig_x, color="red", ls="--", lw=1.2, alpha=0.7,
               label=f"Quasi-original ({xlabels[orig_idx]})")
    ax.scatter([orig_x], [rho_obj[orig_idx]],
               color="red", s=130, marker="*", zorder=20,
               edgecolors="black", linewidths=0.5)

    ax.axhline(0, color="black", ls="-", lw=0.5, alpha=0.4)
    pad = 15
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=12)
    ax.set_xlabel("Hue direction", fontsize=16)
    ax.set_ylabel("Spearman ρ", fontsize=16)
    ax.set_title(f"{title}\n(chroma shift fixed at {quasi_label:+d})",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=12, loc="upper left")
    ax.grid(axis="y", alpha=0.3)


def main():
    ensure_output_dirs()
    print("Loading data ...")
    sf     = load_sub_feature()
    trials = load_all_trials()

    dress_mask    = np.array([sf.loc[sub, "dress_type"] in DRESS_ORD for sub in SUB_LIST])
    dress_ordinal = np.array([DRESS_ORD.get(sf.loc[sub, "dress_type"], -1) for sub in SUB_LIST])
    shoe_ordinal  = np.array([SHOE_ORD[sf.loc[sub, "shoe_type"]] for sub in SUB_LIST])
    n_bb = int((~dress_mask).sum())
    print(f"  Dress: {dress_mask.sum()} subjects included (BB excluded: n={n_bb})")

    print("Computing chroma shift profiles ...")
    prof_dress_cs      = chroma_shift_profile(trials, "dress",   250,
                                              dress_ordinal, mask=dress_mask)
    prof_dress_ctrl_cs = chroma_shift_profile(trials, "control", 250,
                                              dress_ordinal, mask=dress_mask)
    prof_shoe_cs       = chroma_shift_profile(trials, "shoe",    180, shoe_ordinal)
    prof_shoe_ctrl_cs  = chroma_shift_profile(trials, "control", 180, shoe_ordinal)

    print("Computing hue rotation profiles ...")
    prof_dress_hr      = hue_rotation_profile(trials, "dress",   QUASI_ALPHA["dress"],
                                              dress_ordinal, mask=dress_mask)
    prof_dress_ctrl_hr = hue_rotation_profile(trials, "control", QUASI_ALPHA["dress"],
                                              dress_ordinal, mask=dress_mask)
    prof_shoe_hr       = hue_rotation_profile(trials, "shoe",    QUASI_ALPHA["shoe"],
                                              shoe_ordinal)
    prof_shoe_ctrl_hr  = hue_rotation_profile(trials, "control", QUASI_ALPHA["shoe"],
                                              shoe_ordinal)

    print("Generating figure ...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.subplots_adjust(hspace=0.38, wspace=0.34, bottom=0.13)

    plot_chroma_shift_profile(
        axes[0, 0], prof_dress_cs, prof_dress_ctrl_cs,
        quasi_alpha=QUASI_ALPHA["dress"],
        title="Dress (hue = 253°): ρ vs chroma shift",
        obje_color=OBJE_COLOR["dress"])

    plot_chroma_shift_profile(
        axes[0, 1], prof_shoe_cs, prof_shoe_ctrl_cs,
        quasi_alpha=QUASI_ALPHA["shoe"],
        title="Shoe (hue = 180°): ρ vs chroma shift",
        obje_color=OBJE_COLOR["shoe"],
        note="n(WP) = 2: limited power")

    plot_hue_rotation_profile(
        axes[1, 0], prof_dress_hr, prof_dress_ctrl_hr,
        original_hue=QUASI_HUE["dress"],
        quasi_alpha=QUASI_ALPHA["dress"],
        title="Dress: ρ vs hue direction",
        obje_color=OBJE_COLOR["dress"])

    plot_hue_rotation_profile(
        axes[1, 1], prof_shoe_hr, prof_shoe_ctrl_hr,
        original_hue=QUASI_HUE["shoe"],
        quasi_alpha=QUASI_ALPHA["shoe"],
        title="Shoe: ρ vs hue direction",
        obje_color=OBJE_COLOR["shoe"],
        note="n(WP) = 2: limited power")

    for row_axes in [axes[0], axes[1]]:
        ylims = [ax.get_ylim() for ax in row_axes]
        ymin = min(y[0] for y in ylims)
        ymax = max(y[1] for y in ylims)
        for ax in row_axes:
            ax.set_ylim(ymin, ymax+0.3)

    for ax, label in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.text(-0.15, 1.09, label, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top")

    add_hue_bar_x(fig, axes[1, 0])
    add_hue_bar_x(fig, axes[1, 1])

    savefig(fig, OUT_SUBDIR, "Fig_CorrelationProfile_OriginalPerception")
    plt.close(fig)

    print("\n" + "=" * 68)
    print("Chroma shift profiles")
    print("=" * 68)
    for prof, label, quasi in [
        (prof_dress_cs,      "Dress hue=253° (object)",  QUASI_ALPHA["dress"]),
        (prof_dress_ctrl_cs, "Dress hue=253° (control)", QUASI_ALPHA["dress"]),
        (prof_shoe_cs,       "Shoe  hue=180° (object)",  QUASI_ALPHA["shoe"]),
        (prof_shoe_ctrl_cs,  "Shoe  hue=180° (control)", QUASI_ALPHA["shoe"]),
    ]:
        print(f"\n{label}:")
        for _, row in prof.iterrows():
            cs = int(row["chroma_shift"]) // ALPHA_SCALE
            sig = "*" if row["p"] < 0.05 else " "
            qo  = " <-- quasi-original" if row["chroma_shift"] == quasi else ""
            print(f"  cs={cs:+3d}:  rho={row['rho']:+.3f}  p={row['p']:.4f}{sig}"
                  f"  95%CI=[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]{qo}")

    print("\n" + "=" * 68)
    print("Hue rotation profiles")
    print("=" * 68)
    for prof, label, orig_hue in [
        (prof_dress_hr,      "Dress (object)",  QUASI_HUE["dress"]),
        (prof_dress_ctrl_hr, "Dress (control)", QUASI_HUE["dress"]),
        (prof_shoe_hr,       "Shoe  (object)",  QUASI_HUE["shoe"]),
        (prof_shoe_ctrl_hr,  "Shoe  (control)", QUASI_HUE["shoe"]),
    ]:
        print(f"\n{label}:")
        for _, row in prof.iterrows():
            sig  = "*" if row["p"] < 0.05 else " "
            orig = " <-- original hue" if row["hue_nominal"] == orig_hue else ""
            print(f"  hue={HUE_MEASURED[int(row['hue_nominal'])]:>4s}:  "
                  f"rho={row['rho']:+.3f}  p={row['p']:.4f}{sig}"
                  f"  95%CI=[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]{orig}")

    cs_records = []
    for prof, cond in [
        (prof_dress_cs,      "dress_253_object"),
        (prof_dress_ctrl_cs, "dress_253_control"),
        (prof_shoe_cs,       "shoe_180_object"),
        (prof_shoe_ctrl_cs,  "shoe_180_control"),
    ]:
        tmp = prof.copy()
        tmp["condition"] = cond
        tmp["chroma_shift"] = tmp["chroma_shift"] // ALPHA_SCALE
        cs_records.append(tmp)
    pd.concat(cs_records, ignore_index=True).to_csv(
        output_path(OUT_SUBDIR, "Fig_chroma_shift_profiles.csv"), index=False)

    hr_records = []
    for prof, cond in [
        (prof_dress_hr,      "dress_object"),
        (prof_dress_ctrl_hr, "dress_control"),
        (prof_shoe_hr,       "shoe_object"),
        (prof_shoe_ctrl_hr,  "shoe_control"),
    ]:
        tmp = prof.copy()
        tmp["condition"] = cond
        tmp["hue_measured"] = tmp["hue_nominal"].map(HUE_MEASURED)
        hr_records.append(tmp)
    pd.concat(hr_records, ignore_index=True).to_csv(
        output_path(OUT_SUBDIR, "Fig_hue_rotation_profiles.csv"), index=False)

    print(f"\n  Saved CSVs: Fig_chroma_shift_profiles.csv, "
          f"Fig_hue_rotation_profiles.csv")
    print("Done.")


if __name__ == "__main__":
    main()
