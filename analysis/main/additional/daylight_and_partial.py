"""Daylight axis: SD of the midpoints at 253 deg vs the other hue axes (bootstrap over participants, one-sided),
and the cross-condition correlations with each participant's control midpoint partialled out.
Outputs: output/daylight_test.csv, partial_correlations.csv, report_daylight_partial.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from config import (
    HUE_LIST, OBJE_LIST, SUB_LIST, build_csp_dc_dict,
)

OUT = os.path.join(HERE, "output")
N_BOOT = 10000
DAYLIGHT = 250
RNG = np.random.default_rng(42)


def csp_matrix():
    cs, _, _ = build_csp_dc_dict()
    M = np.full((len(SUB_LIST), len(OBJE_LIST), len(HUE_LIST)), np.nan)
    for i, s in enumerate(SUB_LIST):
        for j, o in enumerate(OBJE_LIST):
            for k, h in enumerate(HUE_LIST):
                M[i, j, k] = cs[f"{o}_{h}_{s}"]
    return M


def b3_daylight(M, L):
    A = L.append
    A("=" * 78)
    A("DAYLIGHT-DIRECTION TEST  (253 deg vs the other hue directions)")
    A("=" * 78)
    A(f"\nOne-sided bootstrap over observers, {N_BOOT} resamples,")
    A("Bonferroni over five objects (alpha = 0.01).")

    kd = HUE_LIST.index(DAYLIGHT)
    other = [k for k in range(len(HUE_LIST)) if k != kd]
    n = M.shape[0]
    rows = []

    for j, obje in enumerate(OBJE_LIST):
        X = M[:, j, :]
        sd = np.nanstd(X, axis=0, ddof=1)
        d_mean_obs = sd[kd] - sd[other].mean()
        d_next_obs = sd[kd] - sd[other].max()
        runner_up = HUE_LIST[other[int(np.argmax(sd[other]))]]

        idx = RNG.integers(0, n, size=(N_BOOT, n))
        bs = np.stack([np.nanstd(X[i], axis=0, ddof=1) for i in idx])
        d_mean = bs[:, kd] - bs[:, other].mean(axis=1)
        d_next = bs[:, kd] - bs[:, other].max(axis=1)

        rows.append(dict(
            obje=obje, sd_daylight=sd[kd],
            sd_next_hue=runner_up, sd_next=sd[other].max(),
            sd_other_mean=sd[other].mean(),
            d_mean=d_mean_obs, p_mean=float((d_mean <= 0).mean()),
            ci_mean_lo=np.percentile(d_mean, 2.5),
            ci_mean_hi=np.percentile(d_mean, 97.5),
            d_next=d_next_obs, p_next=float((d_next <= 0).mean()),
            ci_next_lo=np.percentile(d_next, 2.5),
            ci_next_hi=np.percentile(d_next, 97.5),
        ))

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "daylight_test.csv"), index=False)

    A("\n--- SD of the switching point by hue (C* units) ---")
    A(f"   {'object':<9}" + "".join(f"{h:>8}" for h in HUE_LIST))
    for j, obje in enumerate(OBJE_LIST):
        sd = np.nanstd(M[:, j, :], axis=0, ddof=1)
        A(f"   {obje:<9}" + "".join(
            f"{v:8.2f}" + ("*" if k == kd else " ") for k, v in enumerate(sd)))

    A("\n--- SD(253) - mean(other five) ---")
    A(f"   {'object':<9}{'d':>8}{'95% CI':>18}{'p':>10}")
    for _, r in D.iterrows():
        A(f"   {r.obje:<9}{r.d_mean:8.2f}"
          f"   [{r.ci_mean_lo:+6.2f},{r.ci_mean_hi:+6.2f}]{r.p_mean:10.4f}"
          + ("  *" if r.p_mean < 0.01 else ""))

    A("\n--- SD(253) - max(other five)  (reported in the paper) ---")
    A(f"   {'object':<9}{'runner-up':>11}{'d':>8}{'95% CI':>18}{'p':>10}")
    for _, r in D.iterrows():
        A(f"   {r.obje:<9}{int(r.sd_next_hue):>9}deg{r.d_next:8.2f}"
          f"   [{r.ci_next_lo:+6.2f},{r.ci_next_hi:+6.2f}]{r.p_next:10.4f}"
          + ("  *" if r.p_next < 0.01 else ""))
    A("\n   (* = p < 0.01, Bonferroni-corrected, one-sided)")
    return D


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in
                     ((rx, ry), (rx, rz), (ry, rz)))
    den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return (rxy - rxz * ryz) / den if den > 1e-12 else np.nan


def fisher_mean(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float(np.tanh(np.arctanh(np.clip(v, -.9999, .9999)).mean()))


def b2_partial(M, L):
    A = L.append
    A("\n" + "=" * 78)
    A("CORRELATIONS WITH THE CONTROL MIDPOINT PARTIALLED OUT")
    A("=" * 78)
    A("\n(a) partial Spearman, removing each observer's CONTROL switching point")
    A("    in the SAME hue direction")
    A("(b) disattenuated for measurement noise using the signal fractions of reliability.py")

    rel = pd.read_csv(os.path.join(OUT, "reliability_by_condition.csv"))
    relmap = {(r.obje, int(r.hue)): r.signal_fraction for _, r in rel.iterrows()}

    ic = OBJE_LIST.index("control")
    real = [j for j, o in enumerate(OBJE_LIST) if o != "control"]
    rows = []

    for k, hue in enumerate(HUE_LIST):
        z = M[:, ic, k]
        for a in range(len(real)):
            for b in range(a + 1, len(real)):
                ja, jb = real[a], real[b]
                x, y = M[:, ja, k], M[:, jb, k]
                r = stats.spearmanr(x, y)[0]
                rp = partial_spearman(x, y, z)
                ra, rb = relmap[(OBJE_LIST[ja], hue)], relmap[(OBJE_LIST[jb], hue)]
                rows.append(dict(kind="within_hue", hue=hue,
                                 a=OBJE_LIST[ja], b=OBJE_LIST[jb],
                                 r=r, r_partial=rp,
                                 r_disatt=r / np.sqrt(max(ra * rb, 1e-9))))

    for j in real:
        for ka in range(len(HUE_LIST)):
            for kb in range(ka + 1, len(HUE_LIST)):
                x, y = M[:, j, ka], M[:, j, kb]
                z = np.nanmean(M[:, ic, [ka, kb]], axis=1)
                r = stats.spearmanr(x, y)[0]
                rp = partial_spearman(x, y, z)
                ra = relmap[(OBJE_LIST[j], HUE_LIST[ka])]
                rb = relmap[(OBJE_LIST[j], HUE_LIST[kb])]
                rows.append(dict(kind="within_object", obje=OBJE_LIST[j],
                                 hue_a=HUE_LIST[ka], hue_b=HUE_LIST[kb],
                                 r=r, r_partial=rp,
                                 r_disatt=r / np.sqrt(max(ra * rb, 1e-9))))

    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(OUT, "partial_correlations.csv"), index=False)

    for kind, label, pub in (("within_hue",
                              "WITHIN HUE, ACROSS OBJECTS", 0.298),
                             ("within_object",
                              "WITHIN OBJECT, ACROSS HUES", 0.440)):
        g = P[P.kind == kind]
        A(f"\n--- {label} ---")
        A(f"   mean rho in the paper (real objects)   = {pub:.3f}")
        A(f"   recomputed  mean rho                   = {fisher_mean(g.r):.3f}")
        A(f"   PARTIAL (control removed)              = {fisher_mean(g.r_partial):.3f}")
        A(f"   disattenuated for measurement noise    = {fisher_mean(g.r_disatt):.3f}")
        drop = fisher_mean(g.r) - fisher_mean(g.r_partial)
        A(f"   -> partialling out the control removes {drop:+.3f} of the correlation")

    A("\n--- within-object, by object ---")
    A(f"   {'object':<9}{'raw':>9}{'partial':>9}{'disatt':>9}")
    for o in [OBJE_LIST[j] for j in real]:
        g = P[(P.kind == "within_object") & (P.obje == o)]
        A(f"   {o:<9}{fisher_mean(g.r):9.3f}{fisher_mean(g.r_partial):9.3f}"
          f"{fisher_mean(g.r_disatt):9.3f}")

    A("\n--- within-hue, by hue ---")
    A(f"   {'hue':>5}{'raw':>9}{'partial':>9}{'disatt':>9}")
    for h in HUE_LIST:
        g = P[(P.kind == "within_hue") & (P.hue == h)]
        A(f"   {h:>5}{fisher_mean(g.r):9.3f}{fisher_mean(g.r_partial):9.3f}"
          f"{fisher_mean(g.r_disatt):9.3f}")
    return P


def main():
    M = csp_matrix()
    L = []
    b3_daylight(M, L)
    b2_partial(M, L)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "report_daylight_partial.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
