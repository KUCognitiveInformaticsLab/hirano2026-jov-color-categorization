"""Table 3: within-observer standard error (bootstrap over the three repetitions, seed 42) and between-observer SD
of the boundary midpoints; signal fraction; share of clamped boundaries.
Outputs: output/boundaries_recomputed.csv (read by later scripts), reliability_by_condition.csv, report_reliability.txt
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from config import (
    HUE_LIST, OBJE_LIST, SUB_LIST, build_alpha_to_chroma_maps,
)
from estimator import fit_batched, fit_sklearn

ANA = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

N_BOOT = 2000
RNG = np.random.default_rng(42)


def load_trials():
    rows = []
    for f in sorted(glob.glob(os.path.join(ANA, "..", "..", "data", "main", "raw", "Sub*.csv"))):
        sub = os.path.splitext(os.path.basename(f))[0].split("_")[0]
        if sub not in SUB_LIST:
            continue
        d = pd.read_csv(f)
        d = d[(d.Answer_light.notna()) & (d.Answer_dark.notna()) & (d.alpha.notna())]
        d = d[d.obje.isin(OBJE_LIST)]
        d = d.assign(subject=sub)
        rows.append(d[["subject", "obje", "hue", "alpha",
                       "Answer_light", "Answer_dark"]])
    d = pd.concat(rows, ignore_index=True)
    d["hue"] = d.hue.astype(int)
    d["alpha"] = d.alpha.astype(float)
    d["y_light"] = (d.Answer_light == -1).astype(int)
    d["y_dark"] = (d.Answer_dark != 1).astype(int)
    return d


def main():
    trials = load_trials()
    maps = build_alpha_to_chroma_maps()
    print(f"loaded {len(trials)} trials / {trials.subject.nunique()} subjects")

    recs = []
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            fL = maps[(obje, hue, "lighter")]
            fD = maps[(obje, hue, "darker")]
            block = trials[(trials.obje == obje) & (trials.hue == hue)]
            for sub in SUB_LIST:
                s = block[block.subject == sub]
                if s.empty:
                    continue
                a = s.alpha.values
                xL = fL(a).astype(float)
                xD = fD(a).astype(float)
                yL = s.y_light.values.astype(int)
                yD = s.y_dark.values.astype(int)

                tL, slL = fit_sklearn(xL, yL)
                tD, slD = fit_sklearn(xD, yD)
                loL, hiL = xL.min(), xL.max()
                loD, hiD = xD.min(), xD.max()
                cL = (tL <= loL + 1e-9) or (tL >= hiL - 1e-9)
                cD = (tD <= loD + 1e-9) or (tD >= hiD - 1e-9)

                idx_all = np.empty((N_BOOT, len(a)), dtype=int)
                pos = 0
                for lev in np.unique(a):
                    w = np.flatnonzero(a == lev)
                    pick = w[RNG.integers(0, len(w), size=(N_BOOT, len(w)))]
                    idx_all[:, pos:pos + len(w)] = pick
                    pos += len(w)
                bYL = yL[idx_all]
                bYD = yD[idx_all]
                bXL = xL[idx_all]
                bXD = xD[idx_all]
                order = np.argsort(a, kind="stable")
                xL_s, xD_s = xL[order], xD[order]
                btL, _ = fit_batched(xL_s, bYL)
                btD, _ = fit_batched(xD_s, bYD)
                bmid = (btL + btD) / 2

                recs.append(dict(
                    obje=obje, hue=hue, subject=sub,
                    thr_light=tL, thr_dark=tD, midpoint=(tL + tD) / 2,
                    slope_light=slL, slope_dark=slD,
                    clamped_light=bool(cL), clamped_dark=bool(cD),
                    se_light=btL.std(ddof=1), se_dark=btD.std(ddof=1),
                    se_mid=bmid.std(ddof=1),
                ))
        print(f"  done {obje}")

    R = pd.DataFrame(recs)

    lut = pd.read_csv(os.path.join(OUT, "measured_dC_lookup.csv"))
    c0 = lut[lut.chroma_shift == 0].set_index("hue")[["c_L", "c_D"]]
    R["t_light"] = R.thr_light - R.hue.map(c0.c_L)
    R["t_dark"] = R.thr_dark - R.hue.map(c0.c_D)
    R["separation"] = R.t_dark - R.t_light
    R.to_csv(os.path.join(OUT, "boundaries_recomputed.csv"), index=False)

    bl = pd.read_csv(os.path.join(ANA, "..", "..", "data", "main", "derived",
                                  "border_light_dc.csv"), index_col=0)
    bd = pd.read_csv(os.path.join(ANA, "..", "..", "data", "main", "derived",
                                  "border_dark_dc.csv"), index_col=0)
    dL = np.array([r.thr_light - bl.at[r.subject, f"{r.obje}_{r.hue}"]
                   for _, r in R.iterrows()], float)
    dD = np.array([r.thr_dark - bd.at[r.subject, f"{r.obje}_{r.hue}"]
                   for _, r in R.iterrows()], float)

    out = []
    for (obje, hue), g in R.groupby(["obje", "hue"], sort=False):
        v_obs = g.midpoint.var(ddof=1)
        v_err = float((g.se_mid ** 2).mean())
        v_true = max(v_obs - v_err, 0.0)
        out.append(dict(obje=obje, hue=hue, n=len(g),
                        sd_observed=np.sqrt(v_obs), sd_error=np.sqrt(v_err),
                        sd_true=np.sqrt(v_true),
                        signal_fraction=v_true / v_obs if v_obs > 0 else np.nan,
                        mean_separation=g.separation.mean(),
                        pct_clamped=100 * (g.clamped_light | g.clamped_dark).mean()))
    D = pd.DataFrame(out)
    D.to_csv(os.path.join(OUT, "reliability_by_condition.csv"), index=False)

    L, A = [], None
    A = L.append
    A("=" * 78)
    A("MEASUREMENT NOISE vs TRUE INDIVIDUAL DIFFERENCES")
    A("=" * 78)
    A(f"\nBootstrap: {N_BOOT} resamples of the 3 repeats within each of the 11")
    A("chroma-shift levels, jointly for the lighter and darker targets.")
    A(f"\nReproduction of data/main/derived/border_*_dc.csv  (n={len(dL)} cells):")
    A(f"   lighter  mean|d|={np.abs(dL).mean():.4f}  max|d|={np.abs(dL).max():.4f}"
      f"   agree<0.01 : {100*(np.abs(dL)<0.01).mean():.1f}%")
    A(f"   darker   mean|d|={np.abs(dD).mean():.4f}  max|d|={np.abs(dD).max():.4f}"
      f"   agree<0.01 : {100*(np.abs(dD)<0.01).mean():.1f}%")

    A("\n" + "-" * 78)
    A("CLAMPED BOUNDARIES (threshold pinned at the edge of the range)")
    A("-" * 78)
    A(f"   lighter target : {100*R.clamped_light.mean():5.1f} %"
      f"  ({R.clamped_light.sum()} / {len(R)})")
    A(f"   darker  target : {100*R.clamped_dark.mean():5.1f} %"
      f"  ({R.clamped_dark.sum()} / {len(R)})")
    A(f"   either         : {100*(R.clamped_light|R.clamped_dark).mean():5.1f} %")
    A("\n   by object (% of cells with either boundary clamped):")
    for o in OBJE_LIST:
        g = R[R.obje == o]
        A(f"     {o:<8} {100*(g.clamped_light|g.clamped_dark).mean():5.1f} %"
          f"   (lighter {100*g.clamped_light.mean():4.1f} %,"
          f" darker {100*g.clamped_dark.mean():4.1f} %)")

    A("\n" + "-" * 78)
    A("VARIANCE DECOMPOSITION  (achromatic boundary midpoint, C* units)")
    A("-" * 78)
    A(f"\n   {'object':<9}{'hue':>5}{'SD_obs':>9}{'SD_err':>9}{'SD_true':>9}"
      f"{'signal':>9}{'clamp%':>8}")
    for _, r in D.iterrows():
        A(f"   {r.obje:<9}{int(r.hue):>5}{r.sd_observed:9.2f}{r.sd_error:9.2f}"
          f"{r.sd_true:9.2f}{r.signal_fraction:9.3f}{r.pct_clamped:8.1f}")

    A("\n   --- averaged over the six hue conditions ---")
    A(f"   {'object':<9}{'SD_obs':>9}{'SD_err':>9}{'SD_true':>9}{'signal':>9}")
    for o in OBJE_LIST:
        g = D[D.obje == o]
        A(f"   {o:<9}{g.sd_observed.mean():9.2f}{g.sd_error.mean():9.2f}"
          f"{g.sd_true.mean():9.2f}{g.signal_fraction.mean():9.3f}")

    ro, co = D[D.obje != "control"], D[D.obje == "control"]
    A(f"\n   real objects : SD_obs={ro.sd_observed.mean():.2f}"
      f"  SD_err={ro.sd_error.mean():.2f}  SD_true={ro.sd_true.mean():.2f}"
      f"  signal={ro.signal_fraction.mean():.3f}")
    A(f"   control      : SD_obs={co.sd_observed.mean():.2f}"
      f"  SD_err={co.sd_error.mean():.2f}  SD_true={co.sd_true.mean():.2f}"
      f"  signal={co.signal_fraction.mean():.3f}")

    A("\n" + "-" * 78)
    A("BOUNDARY SEPARATION on the common translation axis t  (C* units)")
    A("-" * 78)
    A(f"   {'object':<9}{'mean':>9}{'sd':>9}")
    for o in OBJE_LIST:
        g = R[R.obje == o]
        A(f"   {o:<9}{g.separation.mean():9.2f}{g.separation.std():9.2f}")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "report_reliability.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
