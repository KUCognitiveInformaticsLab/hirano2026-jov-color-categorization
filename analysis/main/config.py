"""Shared settings and helpers for the main-experiment analyses.

- SUB_LIST: analyzed participants, read from data/main/participants.csv (column "included" = 1).
- Raw responses (data/main/raw/SubXXX.csv): Answer_light / Answer_dark = -1 positive color, 0 achromatic,
  +1 negative color. The analyses use rating = -Answer.
- Hue axes are coded by their nominal angles 0, 70, 120, 180, 250, 300 deg (measured: 0, 72, 119, 180, 253, 299).
- alpha (-25 ... +25, step 5) is the chroma-shift level x 5.
- _CS160_LIGHTER / _CS160_DARKER: measured C*_theta of the control targets (Appendix A, Tables 5 and 6), used to
  express boundaries in measured C* units.
- Outputs are written under analysis/main/output/<subfolder>/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_SEED = 42

OBJE_LIST = ["dress", "shoe", "plate", "chair", "control"]
HUE_LIST = [0, 70, 120, 180, 250, 300]
_PARTICIPANTS = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "main", "participants.csv"))
SUB_LIST = sorted(_PARTICIPANTS.loc[_PARTICIPANTS["included"] == 1, "SubID"])
OBJE_NAME_LIST = ["Dress", "Shoe", "Plate", "Chair", "Control"]

N_SUBJECTS = len(SUB_LIST)
N_BOOTSTRAP = 10000

ALPHA_SCALE = 5
N_BOOTSTRAP_CORR = 2000
SAMPLE_SIZE = N_SUBJECTS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
DATA_DIR = os.path.join(REPO_DIR, "data", "main", "raw")
PARTICIPANTS_CSV = os.path.join(REPO_DIR, "data", "main", "participants.csv")
LOGISTIC_DIR = os.path.join(REPO_DIR, "data", "main", "derived")
STIMULUS_DIR = os.path.join(REPO_DIR, "stimuli", "images")
STIMULUS_DEF_DIR = os.path.join(REPO_DIR, "stimuli")
EXPERIMENT_DIR = os.path.join(REPO_DIR, "experiment")
CALIBRATION_DIR = os.path.join(REPO_DIR, "data", "monitor_calibration")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

OUTPUT_SUBDIRS = [
    "OriginalPerception_CSP_Boxplot",
    "OriginalPerception_CorrelationProfile",
    "QuasiOriginal_ChromaticityOverlay",
    "CSP_DistributionAndSTD",
    "IndividualDiff_WithinHue",
    "IndividualDiff_WithinObject",
    "PerceptualType_Proportion",
    "MonitorGamut",
]


def ensure_output_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for sub in OUTPUT_SUBDIRS:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)


def output_path(subdir, filename):
    return os.path.join(OUTPUT_DIR, subdir, filename)


def load_border_dc_data():
    border_light_dc_df = pd.read_csv(
        os.path.join(LOGISTIC_DIR, "border_light_dc.csv"), index_col=0
    )
    border_dark_dc_df = pd.read_csv(
        os.path.join(LOGISTIC_DIR, "border_dark_dc.csv"), index_col=0
    )
    return border_light_dc_df, border_dark_dc_df


def build_csp_dc_dict(border_light_dc_df=None, border_dark_dc_df=None):
    if border_light_dc_df is None or border_dark_dc_df is None:
        border_light_dc_df, border_dark_dc_df = load_border_dc_data()

    cs_dict, light_dict, dark_dict = {}, {}, {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            for sub in SUB_LIST:
                col = f"{obje}_{hue}"
                bl = border_light_dc_df.at[sub, col]
                bd = border_dark_dc_df.at[sub, col]
                key = f"{obje}_{hue}_{sub}"
                cs_dict[key]    = (bl + bd) / 2
                light_dict[key] = bl
                dark_dict[key]  = bd
    return cs_dict, light_dict, dark_dict


def load_border_data():
    border_light_df = pd.read_csv(
        os.path.join(LOGISTIC_DIR, "border_light.csv"), index_col=0
    )
    border_dark_df = pd.read_csv(
        os.path.join(LOGISTIC_DIR, "border_dark.csv"), index_col=0
    )
    return border_light_df, border_dark_df


def build_switching_point_dicts(border_light_df=None, border_dark_df=None):
    if border_light_df is None or border_dark_df is None:
        border_light_df, border_dark_df = load_border_data()

    cs_dict, light_dict, dark_dict = {}, {}, {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            for sub in SUB_LIST:
                bl = border_light_df.at[sub, f"{obje}_{hue}"]
                bd = border_dark_df.at[sub, f"{obje}_{hue}"]
                key = f"{obje}_{hue}_{sub}"
                cs_dict[key] = (bl + bd) / 2
                light_dict[key] = bl
                dark_dict[key] = bd
    return cs_dict, light_dict, dark_dict


_ALPHA_STEP5 = list(range(-25, 26, 5))

_CS160_LIGHTER = {
    0:   [-10.4,  -5.6,  -0.9,   4.4,   9.4,  14.1,  19.2,  24.3,  29.2,  36.1,  41.2],
    70:  [-11.2,  -5.5,   0.5,   5.1,  11.1,  15.3,  20.8,  26.2,  31.7,  36.5,  42.1],
    120: [-11.5,  -5.8,   0.3,   5.2,   9.4,  15.3,  20.7,  26.0,  30.8,  36.5,  42.4],
    180: [ -9.8,  -5.5,   0.1,   4.1,   9.5,  14.3,  19.3,  24.3,  30.6,  34.8,  40.3],
    250: [ -9.8,  -4.2,   1.0,   6.7,  11.1,  16.4,  22.5,  28.4,  33.7,  38.1,  43.5],
    300: [ -9.6,  -4.0,   0.1,   7.4,  12.5,  17.6,  23.3,  27.3,  32.2,  37.7,  43.2],
}
_CS160_DARKER = {
    0:   [-39.6, -35.8, -30.5, -25.9, -20.5, -14.5, -10.2,  -4.7,  -0.1,   5.5,   9.6],
    70:  [-41.9, -37.9, -30.8, -27.5, -20.7, -15.7, -10.9,  -5.1,   0.2,   4.6,  10.3],
    120: [-41.9, -36.4, -31.7, -27.1, -21.6, -16.7, -11.5,  -6.5,  -0.3,   4.6,   9.5],
    180: [-40.4, -35.6, -30.2, -25.4, -21.0, -15.4, -11.0,  -6.0,  -0.4,   4.5,   9.9],
    250: [-42.3, -37.0, -31.0, -26.0, -20.6, -14.9,  -9.7,  -4.0,   0.5,   6.2,  11.5],
    300: [-42.6, -36.1, -32.2, -25.2, -19.9, -14.5,  -7.7,  -4.0,   0.3,   6.5,  11.5],
}
def build_alpha_to_chroma_maps():
    from scipy.interpolate import interp1d

    maps = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            maps[(obje, hue, "lighter")] = interp1d(
                _ALPHA_STEP5, _CS160_LIGHTER[hue], kind="linear", fill_value="extrapolate")
            maps[(obje, hue, "darker")] = interp1d(
                _ALPHA_STEP5, _CS160_DARKER[hue],  kind="linear", fill_value="extrapolate")
    return maps


def build_dc_switching_point_dict(border_light_df=None, border_dark_df=None,
                                  dc_maps=None):
    if border_light_df is None or border_dark_df is None:
        border_light_df, border_dark_df = load_border_data()
    if dc_maps is None:
        dc_maps = build_alpha_to_chroma_maps()

    cs_dc = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            fl = dc_maps[(obje, hue, "lighter")]
            fd = dc_maps[(obje, hue, "darker")]
            for sub in SUB_LIST:
                bl = border_light_df.at[sub, f"{obje}_{hue}"]
                bd = border_dark_df.at[sub, f"{obje}_{hue}"]
                dl = float(fl(bl)) if not np.isnan(bl) else np.nan
                dd = float(fd(bd)) if not np.isnan(bd) else np.nan
                cs_dc[f"{obje}_{hue}_{sub}"] = (
                    (dl + dd) / 2 if not (np.isnan(dl) or np.isnan(dd)) else np.nan
                )
    return cs_dc


def mean_corr_matrices(matrices, use_fisher=True):
    n = len(matrices)
    if not use_fisher:
        result = np.zeros_like(matrices[0], dtype=float)
        for mat in matrices:
            result += np.asarray(mat, dtype=float)
        return result / n

    size = matrices[0].shape[0]
    diag_mask = np.eye(size, dtype=bool)
    z_sum = np.zeros((size, size), dtype=float)
    for mat in matrices:
        m = np.asarray(mat, dtype=float)
        z_mat = np.zeros_like(m)
        z_mat[~diag_mask] = np.arctanh(np.clip(m[~diag_mask], -0.9999, 0.9999))
        z_sum += z_mat
    z_avg = z_sum / n
    result = np.tanh(z_avg)
    np.fill_diagonal(result, 1.0)
    return result


def mean_corr_from_matrix(corr_matrix, use_fisher=True):
    n = corr_matrix.shape[0]
    mask = ~np.eye(n, dtype=bool)
    off_diag = np.asarray(corr_matrix, dtype=float)[mask]
    if not use_fisher:
        return off_diag.mean()
    z_vals = np.arctanh(np.clip(off_diag, -0.9999, 0.9999))
    return float(np.tanh(z_vals.mean()))


def max_percentile_excluding_x(data_list, x, resolution=0.1):
    data_list = np.asarray(data_list)
    p_values = np.arange(100, 0, -resolution)
    valid_p = 0.0
    for p in p_values:
        low = np.percentile(data_list, p / 2)
        high = np.percentile(data_list, 100 - p / 2)
        if x < low or x > high:
            valid_p = p
        else:
            break
    return round(valid_p, 5)


def Luv2RGB(Luv):
    import colour as colour_lib
    XYZ = colour_lib.Luv_to_XYZ(Luv)
    sRGB = colour_lib.XYZ_to_sRGB(XYZ)
    return np.clip(sRGB, 0, 1)


def savefig(fig, subdir, name_stem, dpi=300):
    for ext in ("eps", "png"):
        path = output_path(subdir, f"{name_stem}.{ext}")
        fig.savefig(path, format=ext, bbox_inches="tight", dpi=dpi)
    print(f"  Saved: {subdir}/{name_stem}.eps / .png")


if __name__ == "__main__":
    print("config.py self-test")
    print(f"  BASE_DIR   = {BASE_DIR}")
    print(f"  DATA_DIR   = {DATA_DIR}")
    print(f"  OUTPUT_DIR = {OUTPUT_DIR}")
    print(f"  N_SUBJECTS = {N_SUBJECTS}")
    print(f"  OBJE_LIST  = {OBJE_LIST}")
    print(f"  HUE_LIST   = {HUE_LIST}")
    print(f"  SUB_LIST   = {SUB_LIST[:3]} ... ({len(SUB_LIST)} total)")

    ensure_output_dirs()
    print("  Output directories created.")

    bl, bd = load_border_data()
    print(f"  border_light shape: {bl.shape}")
    print(f"  border_dark  shape: {bd.shape}")

    cs, lt, dk = build_switching_point_dicts(bl, bd)
    print(f"  Switching-point dicts: {len(cs)} entries each")
    print("  OK")
