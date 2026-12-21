"""Results: correlation across hue axes (same object) as a function of the hue-angle difference; slope per 90 deg
with bootstrap 95 % CI (measured hue angles).
Output: output/report_corr_hue_slope.txt
"""
import os, sys, itertools
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from config import OBJE_LIST, HUE_LIST, SUB_LIST, build_csp_dc_dict, mean_corr_matrices

N_BOOT = 2000
SEED = 42
rng = np.random.default_rng(SEED)
cs, _, _ = build_csp_dc_dict()
H = list(HUE_LIST)
ANG = np.array([0, 72, 119, 180, 253, 299.])
PAIRS = list(itertools.combinations(range(6), 2))
DD = np.array([min(abs(ANG[i] - ANG[j]), 360 - abs(ANG[i] - ANG[j])) for i, j in PAIRS])
ADJ = [(i, (i + 1) % 6) for i in range(6)]
OPP = [(i, i + 3) for i in range(3)]


def blocks(subs):
    return {o: np.array(pd.DataFrame({h: [cs[f"{o}_{h}_{s}"] for s in subs] for h in H}).corr("spearman"))
            for o in OBJE_LIST}


def zmean(v):
    v = np.clip(np.asarray(v, float), -0.9999, 0.9999)
    return float(np.tanh(np.arctanh(v).mean()))


def stats_(b):
    mats = {"real": mean_corr_matrices([b[o] for o in OBJE_LIST[:4]])}
    mats.update({o: b[o] for o in OBJE_LIST})
    out = {}
    for k, M in mats.items():
        adj = zmean([M[i, j] for i, j in ADJ]); opp = zmean([M[i, j] for i, j in OPP])
        r = np.array([M[i, j] for i, j in PAIRS])
        out[k] = dict(adjacent=adj, opposing=opp, diff=adj - opp, slope90=np.polyfit(DD, r, 1)[0] * 90)
    return out


obs = stats_(blocks(SUB_LIST))
boot = {k: {s: [] for s in v} for k, v in obs.items()}
for _ in range(N_BOOT):
    sub = rng.choice(SUB_LIST, len(SUB_LIST), replace=True)
    for k, v in stats_(blocks(sub)).items():
        for s, x in v.items():
            boot[k][s].append(x)
L = [f"seed={SEED}  N_BOOT={N_BOOT}  hue angles={ANG.tolist()}  circular differences={sorted(set(DD.round()))}"]
for k in obs:
    for s in ("adjacent", "opposing", "diff", "slope90"):
        lo, hi = np.nanpercentile(boot[k][s], [2.5, 97.5])
        L.append(f"{k:>8} {s:>9}: {obs[k][s]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
print("\n".join(L))
open(os.path.join(HERE, "output", "report_corr_hue_slope.txt"), "w").write("\n".join(L) + "\n")
