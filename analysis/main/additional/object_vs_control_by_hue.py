"""Table 2 (24 cells): d = SD(object) - SD(control) on the same hue axis; paired bootstrap over participants
(10,000 resamples), two-sided p, Bonferroni alpha = .05/24.
Outputs: output/object_vs_control_by_hue.csv, report_object_vs_control_by_hue.txt
"""
import pandas as pd, numpy as np
D = pd.read_csv('output/boundaries_recomputed.csv')
W = D.pivot_table(index='subject', columns=['obje', 'hue'], values='midpoint')
n = len(W); B = 10000
rng = np.random.default_rng(20261021)
idx = rng.integers(0, n, (B, n))
HUES = [0, 70, 120, 180, 250, 300]; OBJ = ['dress', 'shoe', 'plate', 'chair']
sd = lambda col: W[col].values[idx].std(axis=1, ddof=1)
rows = []
for o in OBJ:
    for h in HUES:
        so, sc = W[(o, h)].values.std(ddof=1), W[('control', h)].values.std(ddof=1)
        diff = sd((o, h)) - sd(('control', h))
        p = min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (B + 1), (np.sum(diff >= 0) + 1) / (B + 1)))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(obje=o, hue=h, sd_obj=so, sd_ctrl=sc, d=so - sc, ci_lo=lo, ci_hi=hi, p_two=p, sig=p < .05 / 24))
R = pd.DataFrame(rows)
R.to_csv('output/object_vs_control_by_hue.csv', index=False)
with open('output/report_object_vs_control_by_hue.txt', 'w') as f:
    f.write(R.round(4).to_string(index=False))
    f.write(f"\n\nalpha = .05/24 = {.05/24:.5f}; significant cells: {int(R.sig.sum())}/24\n")
    f.write("all d > 0: %s\n" % bool((R.d > 0).all()))
    f.write(R.groupby('obje').sig.sum().to_string())
print(open('output/report_object_vs_control_by_hue.txt').read())
