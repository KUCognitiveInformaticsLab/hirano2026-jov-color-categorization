"""Table 1: monitor model (primaries, white, per-channel gamma) from the CS-160 measurements, validated
against the 132 control-stimulus measurements.
Inputs:  data/monitor_calibration/*.xlsx
Outputs: output/monitor_model.json, validation_control.csv, report_monitor_model.txt
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

HUES = [0, 70, 120, 180, 250, 300]
ALPHAS = list(range(-25, 26, 5))
ALPHA_SCALE = 5


def load_ramps():
    d = pd.read_excel(os.path.join(ROOT, "data", "monitor_calibration", "XYZ_measure_RGB255.xlsx"))
    d = d.dropna(subset=["R", "G", "B"])
    d = d[pd.to_numeric(d["B"], errors="coerce").notna()]
    for c in ["R", "G", "B", "X", "Y", "Z"]:
        d[c] = pd.to_numeric(d[c])
    return d.reset_index(drop=True)


def fit_model(ramps):
    black = ramps[(ramps.R == 0) & (ramps.G == 0) & (ramps.B == 0)]
    XYZ_black = black[["X", "Y", "Z"]].values[0].astype(float)

    model = {"XYZ_black": XYZ_black.tolist(), "gamma": {}, "primary_XYZ": {}}

    for i, ch in enumerate("RGB"):
        sel = np.ones(len(ramps), bool)
        for j, other in enumerate("RGB"):
            if j != i:
                sel &= ramps[other].values == 0
        sub = ramps[sel & (ramps[ch].values > 0)]
        v = sub[ch].values.astype(float) / 255.0
        XYZ = sub[["X", "Y", "Z"]].values.astype(float) - XYZ_black
        Yrel = XYZ[:, 1] / XYZ[:, 1].max()
        gamma = float(np.polyfit(np.log(v), np.log(Yrel), 1)[0])
        model["gamma"][ch] = gamma
        top = sub[sub[ch] == 255][["X", "Y", "Z"]].values[0].astype(float) - XYZ_black
        model["primary_XYZ"][ch] = top.tolist()

    M = np.array([model["primary_XYZ"][c] for c in "RGB"]).T
    model["M"] = M.tolist()

    white = ramps[(ramps.R == 255) & (ramps.G == 255) & (ramps.B == 255)]
    XYZ_white_meas = white[["X", "Y", "Z"]].values[0].astype(float)
    XYZ_white_pred = M.sum(axis=1) + XYZ_black
    model["white_measured"] = XYZ_white_meas.tolist()
    model["white_predicted_additive"] = XYZ_white_pred.tolist()
    return model


def rgb8_to_XYZ(rgb8, model):
    M = np.array(model["M"])
    XYZ_black = np.array(model["XYZ_black"])
    g = np.array([model["gamma"][c] for c in "RGB"])
    v = np.clip(np.asarray(rgb8, float) / 255.0, 0, 1)
    lin = v ** g
    return lin @ M.T + XYZ_black


def XYZ_to_upvp(XYZ):
    XYZ = np.atleast_2d(np.asarray(XYZ, float))
    den = XYZ[:, 0] + 15 * XYZ[:, 1] + 3 * XYZ[:, 2]
    den = np.where(den == 0, 1e-12, den)
    return np.stack([4 * XYZ[:, 0] / den, 9 * XYZ[:, 1] / den], axis=1)


def XYZ_to_Luv(XYZ, white):
    XYZ = np.atleast_2d(np.asarray(XYZ, float))
    Yn = white[1]
    upvp = XYZ_to_upvp(XYZ)
    upn, vpn = XYZ_to_upvp(white)[0]
    yr = XYZ[:, 1] / Yn
    L = np.where(yr > (6 / 29) ** 3, 116 * np.cbrt(yr) - 16, (29 / 3) ** 3 * yr)
    u = 13 * L * (upvp[:, 0] - upn)
    v = 13 * L * (upvp[:, 1] - vpn)
    return np.stack([L, u, v], axis=1)


def load_control_measurements():
    raw = pd.read_excel(
        os.path.join(ROOT, "data", "monitor_calibration", "XYZ_measure_control_stimulus.xlsx"), header=None
    )
    rows = []
    for _, r in raw.iterrows():
        for target, c0 in (("lighter", 0), ("darker", 8)):
            tag = r[c0]
            if isinstance(tag, str) and tag.startswith(target):
                continue
            try:
                hue = int(float(tag))
            except (TypeError, ValueError):
                continue
            if hue not in HUES:
                continue
            vals = [pd.to_numeric(r[c0 + k], errors="coerce") for k in range(1, 7)]
            if any(pd.isna(v) for v in vals):
                continue
            rows.append(
                dict(target=target, hue=hue,
                     R=vals[0], G=vals[1], B=vals[2],
                     X=vals[3], Y=vals[4], Z=vals[5])
            )
    d = pd.DataFrame(rows)
    for target in ("lighter", "darker"):
        m = d.target == target
        n = m.sum()
        assert n % len(HUES) == 0, f"{target}: {n} rows not divisible by 6"
        d.loc[m, "alpha"] = np.repeat(ALPHAS[: n // len(HUES)], len(HUES))
    d["alpha"] = d["alpha"].astype(int)
    d["chroma_shift"] = d["alpha"] // ALPHA_SCALE
    return d


def main():
    ramps = load_ramps()
    model = fit_model(ramps)

    ctrl = load_control_measurements()
    XYZ_meas = ctrl[["X", "Y", "Z"]].values.astype(float)
    XYZ_pred = rgb8_to_XYZ(ctrl[["R", "G", "B"]].values.astype(float), model)

    ach = ctrl[(ctrl.R == ctrl.G) & (ctrl.G == ctrl.B)]
    if len(ach):
        white = ach[["X", "Y", "Z"]].values.astype(float).mean(axis=0)
    else:
        white = np.array(model["white_measured"])
    model["reference_white_XYZ"] = white.tolist()
    upn, vpn = XYZ_to_upvp(white)[0]
    model["reference_white_upvp"] = [float(upn), float(vpn)]

    upvp_m, upvp_p = XYZ_to_upvp(XYZ_meas), XYZ_to_upvp(XYZ_pred)
    d_upvp = np.hypot(*(upvp_m - upvp_p).T)
    Luv_m = XYZ_to_Luv(XYZ_meas, white)
    Luv_p = XYZ_to_Luv(XYZ_pred, white)
    dE = np.linalg.norm(Luv_m - Luv_p, axis=1)

    ctrl = ctrl.assign(
        Xp=XYZ_pred[:, 0], Yp=XYZ_pred[:, 1], Zp=XYZ_pred[:, 2],
        d_upvp=d_upvp, dE_uv=dE,
        L_meas=Luv_m[:, 0], u_meas=Luv_m[:, 1], v_meas=Luv_m[:, 2],
    )
    ctrl.to_csv(os.path.join(OUT, "validation_control.csv"), index=False)

    with open(os.path.join(OUT, "monitor_model.json"), "w") as f:
        json.dump(model, f, indent=2)

    L = []
    A = L.append
    A("=" * 72)
    A("MONITOR FORWARD MODEL  (EIZO CS2740, measured with Konica Minolta CS-160)")
    A("=" * 72)
    XYZb = np.array(model["XYZ_black"])
    A(f"\nBlack level          X={XYZb[0]:.2f}  Y={XYZb[1]:.2f}  Z={XYZb[2]:.2f}  cd/m2")
    A("\nPer-channel gamma (log-log fit on black-subtracted luminance):")
    for c in "RGB":
        A(f"   {c}: {model['gamma'][c]:.4f}")

    A("\nPrimaries at full output (black-subtracted):")
    A(f"   {'ch':<4}{'X':>9}{'Y':>9}{'Z':>9}{'x':>9}{'y':>9}{'Y/Ysum':>9}")
    Ysum = sum(model["primary_XYZ"][c][1] for c in "RGB")
    for c in "RGB":
        X, Y, Z = model["primary_XYZ"][c]
        s = X + Y + Z
        A(f"   {c:<4}{X:9.2f}{Y:9.2f}{Z:9.2f}{X/s:9.4f}{Y/s:9.4f}{Y/Ysum:9.4f}")

    A("\n   Relative luminance of primaries  (this monitor vs standards)")
    rel = [model["primary_XYZ"][c][1] / Ysum for c in "RGB"]
    A(f"   measured : R={rel[0]:.4f}  G={rel[1]:.4f}  B={rel[2]:.4f}")
    A("   sRGB     : R=0.2126  G=0.7152  B=0.0722")
    A("   AdobeRGB : R=0.2974  G=0.6273  B=0.0753")

    wm = np.array(model["white_measured"])
    wp = np.array(model["white_predicted_additive"])
    A("\nAdditivity check (R+G+B vs measured white):")
    A(f"   measured  X={wm[0]:.2f} Y={wm[1]:.2f} Z={wm[2]:.2f}")
    A(f"   predicted X={wp[0]:.2f} Y={wp[1]:.2f} Z={wp[2]:.2f}")
    A(f"   luminance error = {100*(wp[1]-wm[1])/wm[1]:+.2f} %")
    d = np.hypot(*(XYZ_to_upvp(wm[None]) - XYZ_to_upvp(wp[None]))[0])
    A(f"   chromaticity error = {d:.5f} du'v'")

    A(f"\nReference white (mean of R=G=B control patches, n={len(ach)}):")
    A(f"   X={white[0]:.2f} Y={white[1]:.2f} Z={white[2]:.2f}"
      f"   u'={upn:.5f} v'={vpn:.5f}")
    A("   (paper Appendix A: u'=0.19740 v'=0.46400 Yn=207.5)")

    A("\n" + "-" * 72)
    A(f"VALIDATION against {len(ctrl)} measured control patches")
    A("-" * 72)
    A(f"   du'v'   mean={d_upvp.mean():.5f}  median={np.median(d_upvp):.5f}"
      f"  p95={np.percentile(d_upvp,95):.5f}  max={d_upvp.max():.5f}")
    A(f"   dE*uv   mean={dE.mean():.2f}     median={np.median(dE):.2f}"
      f"     p95={np.percentile(dE,95):.2f}     max={dE.max():.2f}")
    for t in ("lighter", "darker"):
        s = ctrl[ctrl.target == t]
        A(f"   {t:<8} n={len(s):3d}  du'v' mean={s.d_upvp.mean():.5f}"
          f"  dE*uv mean={s.dE_uv.mean():.2f}")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "report_monitor_model.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
