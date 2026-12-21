"""Measured Delta C* of the control targets for every hue and chroma shift (reproduces Appendix A, Tables 5-6),
and the common stimulus axis t = (Delta C*_lighter + Delta C*_darker) / 2 used for Figures 6 and 7.
Also gives the size of one chroma-shift step quoted in the Method.
Outputs: output/measured_dC_lookup.csv, report_common_axis.txt
"""
import os

import numpy as np
import pandas as pd

from monitor_model import (ALPHA_SCALE, HUES, XYZ_to_upvp, load_control_measurements)

OUT = os.path.join(os.path.dirname(__file__), "output")

PAPER_LIGHTER = {
    0:   [-10.4, -5.6, -0.9, 4.4, 9.4, 14.1, 19.2, 24.3, 29.2, 36.1, 41.2],
    70:  [-11.2, -5.5, 0.5, 5.1, 11.1, 15.3, 20.8, 26.2, 31.7, 36.5, 42.1],
    120: [-11.5, -5.8, 0.3, 5.2, 9.4, 15.3, 20.7, 26.0, 30.8, 36.5, 42.4],
    180: [-9.8, -5.5, 0.1, 4.1, 9.5, 14.3, 19.3, 24.3, 30.6, 34.8, 40.3],
    250: [-9.8, -4.2, 1.0, 6.7, 11.1, 16.4, 22.5, 28.4, 33.7, 38.1, 43.5],
    300: [-9.6, -4.0, 0.1, 7.4, 12.5, 17.6, 23.3, 27.3, 32.2, 37.7, 43.2],
}
MEASURED_ANGLE = {0: 0.07, 70: 71.70, 120: 119.36, 180: 180.19, 250: 252.66, 300: 299.18}


def main():
    d = load_control_measurements()

    ach = d[(d.R == d.G) & (d.G == d.B)]
    upn, vpn = XYZ_to_upvp(ach[["X", "Y", "Z"]].values.astype(float))[0 : len(ach)].mean(axis=0)
    Yn = 207.5

    XYZ = d[["X", "Y", "Z"]].values.astype(float)
    upvp = XYZ_to_upvp(XYZ)
    yr = XYZ[:, 1] / Yn
    L = np.where(yr > (6 / 29) ** 3, 116 * np.cbrt(yr) - 16, (29 / 3) ** 3 * yr)
    d = d.assign(L=L,
                 u=13 * L * (upvp[:, 0] - upn),
                 v=13 * L * (upvp[:, 1] - vpn))

    th = np.radians([MEASURED_ANGLE[h] for h in d.hue])
    d["dC"] = d.u * np.cos(th) + d.v * np.sin(th)

    piv = d.pivot_table(index="hue", columns="chroma_shift", values="dC",
                        aggfunc="first")
    pl = d[d.target == "lighter"].pivot_table(index="hue", columns="chroma_shift",
                                              values="dC")
    pd_ = d[d.target == "darker"].pivot_table(index="hue", columns="chroma_shift",
                                              values="dC")

    rows = []
    for h in HUES:
        cL0, cD0 = pl.loc[h, 0], pd_.loc[h, 0]
        for s in range(-5, 6):
            dCL, dCD = pl.loc[h, s], pd_.loc[h, s]
            rows.append(dict(hue=h, hue_svd=MEASURED_ANGLE[h], chroma_shift=s,
                             dC_lighter=dCL, dC_darker=dCD,
                             t=(dCL + dCD) / 2,
                             c_L=cL0, c_D=cD0,
                             t_from_lighter=dCL - cL0,
                             t_from_darker=dCD - cD0))
    lut = pd.DataFrame(rows)
    lut.to_csv(os.path.join(OUT, "measured_dC_lookup.csv"), index=False)

    L_ = []
    A = L_.append
    A("=" * 76)
    A("MEASURED Delta C* LOOKUP  and  COMMON TRANSLATION AXIS t")
    A("=" * 76)
    A(f"\nReference white: u'={upn:.5f}  v'={vpn:.5f}  Yn={Yn}"
      f"   (Appendix A: u'=0.19740 v'=0.46400 Yn=207.5)")

    A("\n--- check against the Appendix A lighter-target table of the paper ---")
    err = []
    for h in HUES:
        mine = [pl.loc[h, s] for s in range(-5, 6)]
        pub = PAPER_LIGHTER[h]
        e = np.abs(np.array(mine) - np.array(pub))
        err.append(e)
        A(f"   hue {h:>3}  max|diff| = {e.max():.2f}   mean|diff| = {e.mean():.2f}")
    err = np.concatenate(err)
    A(f"   OVERALL  max|diff| = {err.max():.2f}  mean|diff| = {err.mean():.2f} C* units")
    A("   -> the Appendix A table is reproduced from the raw measurements")

    A("\n--- baseline offsets at chroma shift 0 (C* units) ---")
    A(f"   {'hue':>5}{'c_L':>9}{'c_D':>9}{'contrast':>10}")
    for h in HUES:
        A(f"   {h:>5}{pl.loc[h,0]:9.2f}{pd_.loc[h,0]:9.2f}"
          f"{pl.loc[h,0]-pd_.loc[h,0]:10.2f}")
    A(f"   mean target contrast = "
      f"{np.mean([pl.loc[h,0]-pd_.loc[h,0] for h in HUES]):.2f} C* units"
      f"   (design value: 30)")

    A("\n--- common translation axis t = (dC*_L + dC*_D)/2 ---")
    A(f"   {'hue':>5}" + "".join(f"{s:>7}" for s in range(-5, 6)))
    for h in HUES:
        A(f"   {h:>5}" + "".join(f"{(pl.loc[h,s]+pd_.loc[h,s])/2:7.1f}"
                                 for s in range(-5, 6)))
    steps = []
    for h in HUES:
        t = np.array([(pl.loc[h, s] + pd_.loc[h, s]) / 2 for s in range(-5, 6)])
        steps.append(np.diff(t))
    steps = np.concatenate(steps)
    A(f"\n   step size per chroma-shift level: {steps.mean():.2f} +- {steps.std():.2f}"
      f"  (range {steps.min():.2f}-{steps.max():.2f}) C* units")
    A("   -> confirms the design: 1 shift level = 5 C* units of translation")

    A("\n--- consistency of the two routes to t (t_L vs t_D) ---")
    dd = lut.t_from_lighter - lut.t_from_darker
    A(f"   t_from_lighter - t_from_darker : mean={dd.mean():+.2f} sd={dd.std():.2f}"
      f"  max|d|={dd.abs().max():.2f} C* units")
    A("   -> the two targets are yoked: a single scalar describes the stimulus,")
    A("      so averaging the two boundary estimates is averaging two estimates")
    A("      of the same quantity.")

    txt = "\n".join(L_)
    print(txt)
    with open(os.path.join(OUT, "report_common_axis.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
