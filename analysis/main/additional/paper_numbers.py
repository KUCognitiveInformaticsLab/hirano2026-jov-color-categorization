"""Numbers quoted in the text: participants and their reported colors, measured hue angles, quasi-original
definitions, the White-Gold vs Blue-Black comparison, and the correlation averages with bootstrap CIs.
Output: output/report_paper_numbers.txt
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from config import DATA_DIR, HUE_LIST, OBJE_LIST, SUB_LIST
from daylight_and_partial import csp_matrix, fisher_mean

OUT = os.path.join(HERE, "output")
NB = 2000
RNG = np.random.default_rng(42)
L = []
A = L.append


def boot_ci_fisher(vals_fn):
    est = [vals_fn(RNG.integers(0, 27, 27)) for _ in range(NB)]
    est = np.array([e for e in est if np.isfinite(e)])
    return np.percentile(est, 2.5), np.percentile(est, 97.5)


def main():
    M = csp_matrix()
    sf = pd.read_csv(os.path.join(DATA_DIR, "..", "participants.csv"))
    sf = sf[sf.SubID.isin(SUB_LIST)].set_index("SubID").loc[SUB_LIST]

    A("=" * 76)
    A("NUMBERS QUOTED IN THE PAPER")
    A("=" * 76)

    A("\n### Participants")
    A(f"   analysed N = {len(sf)}   age {sf.Age.mean():.1f} +- {sf.Age.std():.1f}"
      f"   ({(sf.Gender=='Male').sum()} male, {(sf.Gender=='Female').sum()} female)")
    A(f"   dress percept : " + ", ".join(
        f"{k}={v}" for k, v in sf.dress_type.value_counts().items())
      + "   (WG = white-gold, BK = blue-black, BB = blue-brown)")
    A(f"   shoe  percept : " + ", ".join(
        f"{k}={v}" for k, v in sf.shoe_type.value_counts().items())
      + "   (TG = grey-turquoise, WP = pink-white)")

    A("\n### Measured hue angles (SVD on the lighter-target control stimuli)")
    lut = pd.read_csv(os.path.join(OUT, "measured_dC_lookup.csv"))
    hb = lut.groupby("hue").hue_svd.first()
    A("   nominal -> measured (rounded, used in the text)")
    for h in HUE_LIST:
        A(f"     {h:>3} deg -> {hb[h]:7.2f} deg  -> reported as {round(hb[h]):3.0f} deg"
          f"   (delta {hb[h]-h:+.2f})")

    A("\n### Dress 253 deg midpoints by reported color of the original photograph (Figure 9)")
    kd, jd = HUE_LIST.index(250), OBJE_LIST.index("dress")
    csp_d = M[:, jd, kd]
    wg = csp_d[(sf.dress_type == "WG").values]
    bk = csp_d[(sf.dress_type == "BK").values]
    U, p = stats.mannwhitneyu(bk, wg, alternative="less")
    rb = 1 - 2 * U / (len(bk) * len(wg))
    A(f"   white-gold  n={len(wg):2d}  mean={wg.mean():6.2f}  median={np.median(wg):6.2f}")
    A(f"   blue-black  n={len(bk):2d}  mean={bk.mean():6.2f}  median={np.median(bk):6.2f}")
    A(f"   Mann-Whitney U={U:.1f}, p={p:.4f}, rank-biserial r={rb:.3f}"
      "   (paper: r = 0.80)")
    ks, js = HUE_LIST.index(180), OBJE_LIST.index("shoe")
    csp_s = M[:, js, ks]
    wp = csp_s[(sf.shoe_type == "WP").values]
    tg = csp_s[(sf.shoe_type == "TG").values]
    A(f"   shoe 180: pink-white n={len(wp)} values="
      f"{np.round(wp,2).tolist()};  grey-turquoise median={np.median(tg):.2f}")

    A("\n### Correlation within the same hue axis, across objects")
    real = [j for j, o in enumerate(OBJE_LIST) if o != "control"]
    allj = list(range(len(OBJE_LIST)))

    def wh(objs, idx=None):
        i = np.arange(27) if idx is None else idx
        v = [stats.spearmanr(M[i, a, k], M[i, b, k])[0]
             for k in range(len(HUE_LIST)) for a, b in combinations(objs, 2)]
        return fisher_mean(v)

    for lab, objs in (("5 objects incl. control (paper: 0.298)", allj),
                      ("4 real objects only (reported in the paper)", real)):
        m = wh(objs)
        lo, hi = boot_ci_fisher(lambda i, o=objs: wh(o, i))
        A(f"   {lab:<45} rho = {m:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")

    A("\n### Correlation within the same object, across hue axes")
    ic = OBJE_LIST.index("control")

    def wo(objs, idx=None, only=None):
        i = np.arange(27) if idx is None else idx
        v = []
        for j in objs:
            for ka, kb in combinations(range(len(HUE_LIST)), 2):
                d = abs(HUE_LIST[ka] - HUE_LIST[kb])
                d = min(d, 360 - d)
                if only == "opposing" and d < 150:
                    continue
                v.append(stats.spearmanr(M[i, j, ka], M[i, j, kb])[0])
        return fisher_mean(v)

    for lab, objs, only in (("real objects, all hue pairs", real, None),
                            ("real objects, opposing hue pairs", real, "opposing"),
                            ("control, all hue pairs", [ic], None),
                            ("control, opposing hue pairs", [ic], "opposing")):
        m = wo(objs, only=only)
        lo, hi = boot_ci_fisher(lambda i, o=objs, y=only: wo(o, i, y))
        A(f"   {lab:<36} rho = {m:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")

    x = M[:, jd, HUE_LIST.index(250)]
    y = M[:, jd, HUE_LIST.index(180)]
    r = stats.spearmanr(x, y)[0]
    bs = [stats.spearmanr(x[i], y[i])[0]
          for i in (RNG.integers(0, 27, 27) for _ in range(NB))]
    A(f"   Dress 253 vs 180                     rho = {r:+.3f}"
      f"   95% CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")

    A("\n### Appendix B  quasi-original Dress vs Shoe response scores")
    tr_path = os.path.join(OUT, "boundaries_recomputed.csv")
    A("   (paper: rho = 0.330, 95% CI [-0.071, 0.653])")
    A("   -> recomputed by Stats_QuasiOriginal_DressShoe.py in the parent folder;")
    A("      the response-score definition lives there, not in this script.")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "report_paper_numbers.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
