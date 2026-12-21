"""Table 2, right-most column: the same comparison pooled over the six hue axes (Bonferroni alpha = .05/4).
Outputs: output/object_vs_control_pooled.csv, report_object_vs_control_pooled.txt
"""
import pandas as pd, numpy as np
D = pd.read_csv('output/boundaries_recomputed.csv')
W = D.pivot_table(index='subject', columns=['obje', 'hue'], values='midpoint')
n = len(W); B = 10000
rng = np.random.default_rng(20261021)
idx = rng.integers(0, n, (B, n))
HUES = [0, 70, 120, 180, 250, 300]; OBJ = ['dress', 'shoe', 'plate', 'chair']
sd_boot = lambda col: W[col].values[idx].std(axis=1, ddof=1)
pooled_boot = lambda o: np.mean([sd_boot((o, h)) for h in HUES], axis=0)
pooled_obs = lambda o: np.mean([W[(o, h)].values.std(ddof=1) for h in HUES])
ctrl_b, ctrl_o = pooled_boot('control'), pooled_obs('control')
ALPHA = .05 / 4
rows = []
for o in OBJ:
    diff = pooled_boot(o) - ctrl_b
    so = pooled_obs(o)
    p = min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (B + 1), (np.sum(diff >= 0) + 1) / (B + 1)))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append(dict(obje=o, sd_obj=so, sd_ctrl=ctrl_o, d=so - ctrl_o, ci_lo=lo, ci_hi=hi, p_two=p, sig=p < ALPHA))
R = pd.DataFrame(rows)
R.to_csv('output/object_vs_control_pooled.csv', index=False)
with open('output/report_object_vs_control_pooled.txt', 'w') as f:
    f.write(R.round(4).to_string(index=False))
    f.write(f"\n\nalpha = .05/4 = {ALPHA:.4f}; significant: {int(R.sig.sum())}/4\n")
print(open('output/report_object_vs_control_pooled.txt').read())
