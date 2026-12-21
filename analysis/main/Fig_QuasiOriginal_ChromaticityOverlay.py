"""Figure B.1 and the chroma ranges quoted in the Method: u*v* distributions of the original photographs and of
the quasi-original stimuli. Needs stimuli/images/ (not distributed).
Output: output/QuasiOriginal_ChromaticityOverlay/ (OriginalQuasiComparison.*, chroma_range_comparison.csv)
"""
import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import colour

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STIMULUS_DIR = os.path.join(SCRIPT_DIR, "..", "..", "stimuli", "images")
EXP_DIR = os.path.join(SCRIPT_DIR, "..", "..", "experiment")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "QuasiOriginal_ChromaticityOverlay")

QUASI_ORIGINAL = {
    "dress": {"hue": 250, "display_hue": 253, "alpha": 10,
              "C_measured":        {"lighter": 28.4, "darker": 4.0},
              "C_measured_signed": {"lighter": 28.4, "darker": -4.0}},
    "shoe":  {"hue": 180, "display_hue": 180, "alpha": 15,
              "C_measured":        {"lighter": 30.6, "darker": 0.5},
              "C_measured_signed": {"lighter": 30.6, "darker": -0.4}},
}

UV_LIM = 60


def load_image_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_to_luv(image_rgb, min_sum=100):
    flat = image_rgb.reshape(-1, 3)
    mask = flat.sum(axis=1) >= min_sum
    flat = flat[mask]
    sRGB = flat.astype(float) / 255.0
    XYZ = colour.sRGB_to_XYZ(sRGB)
    Luv = colour.XYZ_to_Luv(XYZ)
    return Luv, sRGB


def mean_luv_patch(image_rgb, width, height, x, y, r):
    size_ratio = image_rgb.shape[0] / height
    px = round((width / 2 + x) * size_ratio)
    py = round((height / 2 - y) * size_ratio)
    pr = r * size_ratio / 2

    mx, my = np.meshgrid(np.arange(image_rgb.shape[1]),
                         np.arange(image_rgb.shape[0]))
    mask = ((mx - px) ** 2 + (my - py) ** 2) <= pr ** 2

    pixels = image_rgb[mask]
    sRGB = pixels.astype(float) / 255.0
    XYZ = colour.sRGB_to_XYZ(sRGB)
    Luv = colour.XYZ_to_Luv(XYZ)
    return Luv.mean(axis=0)


def Luv2RGB(Luv):
    XYZ = colour.Luv_to_XYZ(Luv)
    sRGB = colour.XYZ_to_sRGB(XYZ)
    return np.clip(sRGB, 0, 1)


def draw_circles(image_rgb, row):
    img = image_rgb.copy()
    for prefix in ["_L", "_D"]:
        x = row[f"x{prefix}"]
        y = row[f"y{prefix}"]
        r = row[f"r{prefix}"]
        size_ratio = img.shape[0] / row["height"]
        px = int(round((row["width"] / 2 + x) * size_ratio))
        py = int(round((row["height"] / 2 - y) * size_ratio))
        pr = int(round(r * size_ratio / 2))
        cv2.circle(img, (px, py), pr, (255, 255, 255), 2)
    return img


def project_onto_axis(uv, hue_angle_deg):
    theta = np.radians(hue_angle_deg)
    unit = np.array([np.cos(theta), np.sin(theta)])
    if np.asarray(uv).ndim == 1:
        return float(np.dot(uv, unit))
    return np.asarray(uv) @ unit


def compute_chroma_stats(Luv, hue_angle_deg, lo=1, hi=99):
    proj = project_onto_axis(Luv[:, 1:3], hue_angle_deg)
    return {
        "C_plo":  float(np.percentile(proj, lo)),
        "C_phi":  float(np.percentile(proj, hi)),
        "C_span": float(np.percentile(proj, hi) - np.percentile(proj, lo)),
        "C_max":  float(proj.max()),
        "C_min":  float(proj.min()),
        "pct_lo": lo,
        "pct_hi": hi,
    }


def plot_uv_scatter(ax, Luv, sRGB, mean_L, mean_D, hue_angle, title,
                    C_measured=None):
    ax.scatter(Luv[:, 1], Luv[:, 2], s=2, color=sRGB, alpha=0.08,
               rasterized=True)

    for mean_val, label in [(mean_L, "Lighter"), (mean_D, "Darker")]:
        ax.scatter(mean_val[1], mean_val[2], s=150,
                   facecolor=Luv2RGB(mean_val), edgecolor="black",
                   linewidth=1.5, zorder=100, label=label)

    if hue_angle is not None:
        theta = np.radians(hue_angle)
        ax.plot([0, UV_LIM * 0.9 * np.cos(theta)],
                [0, UV_LIM * 0.9 * np.sin(theta)],
                lw=1.2, color="gray", ls="--", alpha=0.7)

    ax.axhline(0, color="black", ls=":", lw=0.4)
    ax.axvline(0, color="black", ls=":", lw=0.4)
    ax.set_xlim(-UV_LIM, UV_LIM)
    ax.set_ylim(-UV_LIM, UV_LIM)
    ax.set_aspect("equal")
    ax.set_xlabel("u*", fontsize=15)
    ax.set_ylabel("v*", fontsize=15)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=7, loc="upper right", markerscale=0.6)

    conditions = [("lighter", mean_L, 8), ("darker", mean_D, -12)]
    for cond_key, mean_val, va_off in conditions:
        if C_measured is not None:
            C = C_measured[cond_key]
        else:
            C = np.sqrt(mean_val[1]**2 + mean_val[2]**2)
        txt = f"L*={mean_val[0]:.0f}, C*={C:.1f}"
        ax.annotate(txt, xy=(mean_val[1], mean_val[2]),
                    xytext=(8, va_off), textcoords="offset points",
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="gray", alpha=0.85),
                    zorder=101)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pos_df = pd.read_csv(os.path.join(EXP_DIR, "object_position_setting.csv"),
                         index_col=0)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1],
                                          "wspace": 0.25, "hspace": 0.30})

    chroma_range_rows = []

    for row_idx, obje in enumerate(["dress", "shoe"]):
        qi = QUASI_ORIGINAL[obje]
        hue = qi["hue"]
        display_hue = qi["display_hue"]
        alpha = qi["alpha"]
        C_measured        = qi["C_measured"]
        C_measured_signed = qi["C_measured_signed"]

        pos_row = pos_df[(pos_df["obje"] == obje) & (pos_df["hue"] == hue)].iloc[0]

        orig_path = os.path.join(STIMULUS_DIR, f"The_{obje}.png")
        quasi_path = os.path.join(STIMULUS_DIR,
                                  f"{obje}_hue+{hue}", f"alpha_{alpha}.png")

        img_orig = load_image_rgb(orig_path)
        img_quasi = load_image_rgb(quasi_path)

        Luv_orig, sRGB_orig = image_to_luv(img_orig)
        Luv_quasi, sRGB_quasi = image_to_luv(img_quasi)

        mean_L_orig = mean_luv_patch(img_orig, pos_row.width, pos_row.height,
                                     pos_row.x_L, pos_row.y_L, pos_row.r_L)
        mean_D_orig = mean_luv_patch(img_orig, pos_row.width, pos_row.height,
                                     pos_row.x_D, pos_row.y_D, pos_row.r_D)
        mean_L_quasi = mean_luv_patch(img_quasi, pos_row.width, pos_row.height,
                                      pos_row.x_L, pos_row.y_L, pos_row.r_L)
        mean_D_quasi = mean_luv_patch(img_quasi, pos_row.width, pos_row.height,
                                      pos_row.x_D, pos_row.y_D, pos_row.r_D)

        img_orig_circ = draw_circles(img_orig, pos_row)
        img_quasi_circ = draw_circles(img_quasi, pos_row)

        ax_img_o = axes[row_idx, 0]
        ax_img_o.imshow(img_orig_circ)
        ax_img_o.axis("off")
        label = "Dress" if obje == "dress" else "Shoe"
        ax_img_o.set_title(f"Original #The{label.capitalize()} image", fontsize=13,
                           fontweight="bold")

        plot_uv_scatter(axes[row_idx, 1], Luv_orig, sRGB_orig,
                        mean_L_orig, mean_D_orig, display_hue,
                        f"Original u*v* distribution")

        ax_img_q = axes[row_idx, 2]
        ax_img_q.imshow(img_quasi_circ)
        ax_img_q.axis("off")
        ax_img_q.set_title(f"Quasi-original (hue {display_hue}°, chroma shift=+{alpha/5:.0f})",
                           fontsize=11, fontweight="bold")

        plot_uv_scatter(axes[row_idx, 3], Luv_quasi, sRGB_quasi,
                        mean_L_quasi, mean_D_quasi, display_hue,
                        f"Quasi-original u*v* distribution",
                        C_measured=C_measured)

        print(f"\n=== {obje.capitalize()} ===")
        print(f"  Original   lighter: L*={mean_L_orig[0]:.1f}, "
              f"u*={mean_L_orig[1]:.1f}, v*={mean_L_orig[2]:.1f}")
        print(f"  Original   darker:  L*={mean_D_orig[0]:.1f}, "
              f"u*={mean_D_orig[1]:.1f}, v*={mean_D_orig[2]:.1f}")
        print(f"  Quasi-orig lighter: L*={mean_L_quasi[0]:.1f}, "
              f"u*={mean_L_quasi[1]:.1f}, v*={mean_L_quasi[2]:.1f}")
        print(f"  Quasi-orig darker:  L*={mean_D_quasi[0]:.1f}, "
              f"u*={mean_D_quasi[1]:.1f}, v*={mean_D_quasi[2]:.1f}")

        mid_orig = (mean_L_orig[1:] + mean_D_orig[1:]) / 2
        mid_quasi = (mean_L_quasi[1:] + mean_D_quasi[1:]) / 2
        print(f"  Midpoint orig:  u*={mid_orig[0]:.1f}, v*={mid_orig[1]:.1f}")
        print(f"  Midpoint quasi: u*={mid_quasi[0]:.1f}, v*={mid_quasi[1]:.1f}")
        print(f"  Midpoint error: {np.linalg.norm(mid_orig - mid_quasi):.2f}")

        stats_orig  = compute_chroma_stats(Luv_orig,  display_hue)
        stats_quasi = compute_chroma_stats(Luv_quasi, display_hue)

        C_L_orig  = project_onto_axis(mean_L_orig[1:3],  display_hue)
        C_D_orig  = project_onto_axis(mean_D_orig[1:3],  display_hue)
        C_L_quasi = project_onto_axis(mean_L_quasi[1:3], display_hue)
        C_D_quasi = project_onto_axis(mean_D_quasi[1:3], display_hue)

        C_L_quasi_meas = C_measured_signed["lighter"]
        C_D_quasi_meas = C_measured_signed["darker"]

        target_span_orig       = C_L_orig  - C_D_orig
        target_span_quasi_meas = C_L_quasi_meas - C_D_quasi_meas
        target_span_quasi_srgb = C_L_quasi - C_D_quasi

        lo, hi = stats_orig["pct_lo"], stats_orig["pct_hi"]
        print(f"\n  --- Chroma range along {display_hue}° axis ---")
        print(f"  Full image ({lo}th–{hi}th pct):")
        print(f"    Original:       [{stats_orig['C_plo']:+.1f}, {stats_orig['C_phi']:+.1f}]"
              f"  span = {stats_orig['C_span']:.1f} ΔC*"
              f"  (abs range: [{stats_orig['C_min']:+.1f}, {stats_orig['C_max']:+.1f}])")
        print(f"    Quasi-original: [{stats_quasi['C_plo']:+.1f}, {stats_quasi['C_phi']:+.1f}]"
              f"  span = {stats_quasi['C_span']:.1f} ΔC*"
              f"  (abs range: [{stats_quasi['C_min']:+.1f}, {stats_quasi['C_max']:+.1f}])")
        print(f"  Target patches (lighter − darker), signed ΔC* along {display_hue}° axis:")
        print(f"    Original (sRGB):         lighter={C_L_orig:+.1f}, darker={C_D_orig:+.1f}"
              f"  → span = {target_span_orig:.1f} ΔC*")
        print(f"    Quasi-orig (CS-160 sgn): lighter={C_L_quasi_meas:+.1f}, darker={C_D_quasi_meas:+.1f}"
              f"  → span = {target_span_quasi_meas:.1f} ΔC*")
        print(f"    Quasi-orig (sRGB):       lighter={C_L_quasi:+.1f}, darker={C_D_quasi:+.1f}"
              f"  → span = {target_span_quasi_srgb:.1f} ΔC*")

        for source, st, C_L, C_D, note in [
            ("original",       stats_orig,  C_L_orig,        C_D_orig,        "sRGB_pipeline"),
            ("quasi_original",  stats_quasi, C_L_quasi_meas,  C_D_quasi_meas,  "CS160_signed"),
        ]:
            chroma_range_rows.append({
                "object":           obje,
                "source":           source,
                "hue_deg":          display_hue,
                "chroma_shift":     None if source == "original" else alpha / 5,
                "C_target_lighter": round(C_L, 2),
                "C_target_darker":  round(C_D, 2),
                "target_span":      round(C_L - C_D, 2),
                "C_image_plo":      round(st["C_plo"], 2),
                "C_image_phi":      round(st["C_phi"], 2),
                "C_image_span":     round(st["C_span"], 2),
                "C_image_max":      round(st["C_max"], 2),
                "C_image_min":      round(st["C_min"], 2),
                "pct_range":        f"{lo}-{hi}",
                "note":             note,
            })

    for ext in ("eps", "png"):
        path = os.path.join(OUTPUT_DIR, f"OriginalQuasiComparison.{ext}")
        fig.savefig(path, format=ext, bbox_inches="tight", dpi=300)
    print(f"\n  Saved: OriginalQuasiComparison.eps / .png")
    plt.close(fig)

    csv_path = os.path.join(OUTPUT_DIR, "chroma_range_comparison.csv")
    pd.DataFrame(chroma_range_rows).to_csv(csv_path, index=False)
    print(f"  Saved: chroma_range_comparison.csv")


if __name__ == "__main__":
    main()
