"""Appendix A: converts the CS-160 measurements of the control stimuli to CIE L*u*v* and estimates the measured hue
angle of each axis (line through the origin fitted by SVD). Tables 4, 5, 6 and 7.
Input:  data/monitor_calibration/XYZ_measure_control_stimulus.xlsx
Output: output/MonitorGamut/cs160_luv_measurements.csv, cs160_actual_hue_angles.csv, cs160_polar_plot.*
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import openpyxl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from config import HUE_LIST, ensure_output_dirs, output_path

Y_N = 207.5
u_prime_N = 0.19740
v_prime_N = 0.46400
_s = 9.0 / v_prime_N
X_N = u_prime_N * _s / 4.0 * Y_N
Z_N = (_s - X_N / Y_N - 15.0) / 3.0 * Y_N


def XYZ_to_Luv(X, Y, Z):
    yr = Y / Y_N
    if yr > (6 / 29) ** 3:
        Lstar = 116 * yr ** (1 / 3) - 16
    else:
        Lstar = 903.3 * yr

    denom = X + 15 * Y + 3 * Z
    if denom == 0:
        return Lstar, 0.0, 0.0
    up = 4 * X / denom
    vp = 9 * Y / denom

    ustar = 13 * Lstar * (up - u_prime_N)
    vstar = 13 * Lstar * (vp - v_prime_N)
    return Lstar, ustar, vstar


def Luv_to_Ch(L, u, v):
    C = np.sqrt(u ** 2 + v ** 2)
    h = np.degrees(np.arctan2(v, u)) % 360
    return C, h


def load_xyz_data():
    xlsx_path = os.path.join(BASE_DIR, "..", "..", "data", "monitor_calibration", "XYZ_measure_control_stimulus.xlsx")
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active

    ALPHA_STEPS = list(range(-25, 26, 5))
    records = []

    all_rows = [row for row in ws.iter_rows(values_only=True)]

    block_idx = 0
    row_idx = 0
    while row_idx < len(all_rows) and block_idx < len(ALPHA_STEPS):
        row = all_rows[row_idx]
        if isinstance(row[0], str) and row[0].startswith("lighter"):
            alpha = ALPHA_STEPS[block_idx]
            row_idx += 1
            for _ in range(len(HUE_LIST)):
                if row_idx >= len(all_rows):
                    break
                data_row = all_rows[row_idx]
                hue_val = data_row[0]
                if hue_val is None:
                    row_idx += 1
                    continue
                X_l, Y_l, Z_l = data_row[4], data_row[5], data_row[6]
                X_d, Y_d, Z_d = data_row[12], data_row[13], data_row[14]
                records.append(dict(alpha=alpha, hue=int(hue_val), target="lighter",
                                    X=X_l, Y=Y_l, Z=Z_l))
                records.append(dict(alpha=alpha, hue=int(hue_val), target="darker",
                                    X=X_d, Y=Y_d, Z=Z_d))
                row_idx += 1
            block_idx += 1
        else:
            row_idx += 1

    return pd.DataFrame(records)


def compute_luv(df):
    Lvals, uvals, vvals, Cvals, hvals = [], [], [], [], []
    for _, row in df.iterrows():
        L, u, v = XYZ_to_Luv(row["X"], row["Y"], row["Z"])
        C, h = Luv_to_Ch(L, u, v)
        Lvals.append(L); uvals.append(u); vvals.append(v)
        Cvals.append(C); hvals.append(h)
    df = df.copy()
    df["L"] = Lvals; df["u"] = uvals; df["v"] = vvals
    df["C"] = Cvals; df["h"] = hvals
    return df


def fit_line_through_origin(u_arr, v_arr):
    A = np.column_stack([u_arr, v_arr])
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    direction = Vt[0]
    theta = np.degrees(np.arctan2(direction[1], direction[0])) % 360
    return theta


HUE_COLORS = {
    0:   "#e05050",
    70:  "#c8a000",
    120: "#30a030",
    180: "#00a0b0",
    250: "#4060d0",
    300: "#b040c0",
}
TARGET_MARKERS = {"lighter": "o", "darker": "s"}
TARGET_LABELS  = {"lighter": "Lighter", "darker": "Darker"}


def make_polar_plot(df):
    ensure_output_dirs()

    hue_fit_results = []

    for hue in HUE_LIST:
        sub = df[df["hue"] == hue]
        u_all = sub["u"].values
        v_all = sub["v"].values
        theta = fit_line_through_origin(u_all, v_all)

        C_mean = sub["C"].mean()
        C_max = sub["C"].max()

        t_vec = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
        nom_vec = np.array([np.cos(np.radians(hue)), np.sin(np.radians(hue))])
        if np.dot(t_vec, nom_vec) < 0:
            theta_draw = (theta + 180) % 360
        else:
            theta_draw = theta

        delta = (theta_draw - hue + 180) % 360 - 180

        hue_fit_results.append({
            "hue_nominal": hue,
            "theta_actual": round(theta_draw, 2),
            "delta_theta": round(delta, 2),
            "C_mean": round(C_mean, 2),
            "C_max": round(C_max, 2),
        })

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(1, 1, 1, projection="polar")

    C_max_all = df["C"].max()
    c_ticks = np.arange(5, C_max_all + 5, 5)
    ax.set_yticks(c_ticks)
    ax.set_yticklabels([f"{int(c)}" for c in c_ticks], fontsize=7)
    ax.yaxis.set_tick_params(labelcolor="gray")
    ax.set_rlabel_position(22.5)

    for hue in HUE_LIST:
        color = HUE_COLORS[hue]
        sub = df[df["hue"] == hue]

        for target, marker in TARGET_MARKERS.items():
            tsub = sub[sub["target"] == target].sort_values("alpha")
            theta_rad = np.radians(tsub["h"].values)
            C_vals = tsub["C"].values
            ax.plot(theta_rad, C_vals, marker=marker,
                    color=color, markersize=3.5, linewidth=0.6,
                    alpha=0.85)

        res = next(r for r in hue_fit_results if r["hue_nominal"] == hue)
        theta_actual_rad = np.radians(res["theta_actual"])
        ax.annotate("", xy=(theta_actual_rad, res["C_max"] * 1.05),
                    xytext=(theta_actual_rad, 0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
        ax.text(theta_actual_rad, res["C_max"] * 1.15,
                f"{res['theta_actual']:.1f}°", color=color,
                fontsize=7, ha="center", va="center")

        theta_nom_rad = np.radians(hue)
        ax.plot([theta_nom_rad, theta_nom_rad],
                [0, res["C_max"] * 0.9],
                linestyle=":", color=color, linewidth=1.0, alpha=0.5)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_title("Polar plot: C* vs hue angle\n"
                 "(arrows=actual, dotted=nominal)",
                 fontsize=11, pad=15)
    ax.tick_params(labelsize=8)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color=HUE_COLORS[h],
                   label=f"{h}°", markersize=6, linewidth=0)
        for h in HUE_LIST
    ]
    legend_handles += [
        plt.Line2D([0], [0], marker="o", color="gray",
                   label="Lighter", markersize=6, linewidth=0),
        plt.Line2D([0], [0], marker="s", color="gray",
                   label="Darker", markersize=6, linewidth=0),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="upper left",
              bbox_to_anchor=(1.05, 1.0), framealpha=0.7)

    fig.tight_layout()

    for ext in ("eps", "png"):
        path = output_path("MonitorGamut", f"cs160_polar_plot.{ext}")
        fig.savefig(path, format=ext, bbox_inches="tight", dpi=150)
        print(f"  Saved: {path}")

    plt.close(fig)
    return hue_fit_results


def main():
    ensure_output_dirs()

    print("=== CS-160 XYZ -> L*u*v* ===")
    print(f"reference white: u'_n={u_prime_N:.5f}, v'_n={v_prime_N:.5f}, Y_n={Y_N}")
    print(f"  X_n={X_N:.2f}, Y_n={Y_N:.2f}, Z_n={Z_N:.2f}")

    df = load_xyz_data()
    print(f"\nLoaded {len(df)} measurements ({df['alpha'].nunique()} α-levels × "
          f"{df['hue'].nunique()} hues × 2 targets)")

    df = compute_luv(df)

    print("\n=== L* summary (chroma shift 0) ===")
    a0 = df[df["alpha"] == 0]
    print(f"  Lighter: mean={a0[a0['target']=='lighter']['L'].mean():.1f}, "
          f"std={a0[a0['target']=='lighter']['L'].std():.2f}")
    print(f"  Darker:  mean={a0[a0['target']=='darker']['L'].mean():.1f}, "
          f"std={a0[a0['target']=='darker']['L'].std():.2f}")

    print("\n=== polar plot ===")
    hue_fit_results = make_polar_plot(df)

    print("\n=== measured hue angle (line through the origin) ===")
    print(f"{'Nominal':>9s} {'Actual θ':>10s} {'Δθ':>8s}  "
          f"{'C* mean':>8s} {'C* max':>8s}")
    print("-" * 52)
    for r in hue_fit_results:
        print(f"{r['hue_nominal']:8d}° {r['theta_actual']:9.2f}° "
              f"{r['delta_theta']:+8.2f}°  "
              f"{r['C_mean']:8.1f}  {r['C_max']:8.1f}")

    df_res = pd.DataFrame(hue_fit_results)
    csv_path = output_path("MonitorGamut", "cs160_actual_hue_angles.csv")
    df_res.to_csv(csv_path, index=False, float_format="%.2f")
    print(f"\nSaved: {csv_path}")

    luv_csv = output_path("MonitorGamut", "cs160_luv_measurements.csv")
    df.to_csv(luv_csv, index=False, float_format="%.4f")
    print(f"Saved: {luv_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()
