"""Results (measurement noise): within-observer SE and SD_obs/SE ratio for all series vs series without a clamped
boundary, and the ratios after the sqrt(2/3) correction for bootstrapping three repetitions.
Output: output/report_se_clamped_vs_unclamped.txt
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = pd.read_csv(os.path.join(HERE, "output", "boundaries_recomputed.csv"))
R["clamped"] = R.clamped_light | R.clamped_dark
rows = []
for (o, h), g in R.groupby(["obje", "hue"], sort=False):
    u = g[~g.clamped]
    rows.append(dict(obje=o, hue=h, n_all=len(g), n_unc=len(u),
                     se_all=np.sqrt((g.se_mid ** 2).mean()), sd_all=g.midpoint.std(ddof=1),
                     se_unc=np.sqrt((u.se_mid ** 2).mean()) if len(u) > 2 else np.nan,
                     sd_unc=u.midpoint.std(ddof=1) if len(u) > 2 else np.nan))
D = pd.DataFrame(rows)
L = ["mean over six hue axes (cells with <3 unclamped observers excluded from *_unc)"]
for o, g in D.groupby("obje", sort=False):
    L.append(f"{o:<8} clamped obs={100*(1-g.n_unc.sum()/g.n_all.sum()):4.1f}%  "
             f"SE_all={g.se_all.mean():4.2f} SD_all={g.sd_all.mean():4.2f} ratio={g.sd_all.mean()/g.se_all.mean():3.1f} | "
             f"SE_unc={g.se_unc.mean():4.2f} SD_unc={g.sd_unc.mean():4.2f} ratio_unc={g.sd_unc.mean()/g.se_unc.mean():3.1f} "
             f"(cells used {g.se_unc.notna().sum()}/6, min n_unc={g.n_unc.min()}) | "
             f"ratio with SE/sqrt(2/3) : {g.sd_all.mean()/(g.se_all.mean()/np.sqrt(2/3)):3.1f}")
t = "\n".join(L); print(t)
open(os.path.join(HERE, "output", "report_se_clamped_vs_unclamped.txt"), "w").write(t + "\n")
