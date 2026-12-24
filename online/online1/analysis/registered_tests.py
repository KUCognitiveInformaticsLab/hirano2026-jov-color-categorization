"""Online1: the tests as registered (https://osf.io/h3n9e/). See docs/PREREGISTRATION_DEVIATIONS.md.

Retention = the response to a rotated image falls in the same category as the response to the 0-deg image
(Other - Other counts as retained, as registered).
Sample: all 400 respondents (the color-vision screen was not a registered exclusion criterion);
the 365 screen-passing respondents of the paper are shown for comparison.
Coding: raw = chosen options; recl = after coding the free text of Other, as in the paper.
Output: output/report_registered_tests.txt
Run:  python registered_tests.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import online1_coding as m

HERE = Path(__file__).resolve().parent


def p_str(p):
    return "p < .0001" if p < 1e-4 else f"p = {p:.4f}"


def report(d, coding):
    n, L = len(d), []
    s, r = d[f"retention_shoe_{coding}"], d[f"retention_dress_{coding}"]
    diff = s - r
    t = stats.ttest_rel(s, r)
    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    w = stats.wilcoxon(diff)
    L.append(f"  H0  retention Shoe {s.mean():.3f}, Dress {r.mean():.3f}; difference {diff.mean():.3f} "
             f"[{diff.mean() - half:.3f}, {diff.mean() + half:.3f}], t({n - 1}) = {t.statistic:.2f}, {p_str(t.pvalue)}, "
             f"dz = {diff.mean() / diff.std(ddof=1):.2f}; Wilcoxon {p_str(w.pvalue)}")
    for a in m.ANGLES:
        x, y = d[f"retained_shoe_{a}_{coding}"], d[f"retained_dress_{a}_{coding}"]
        b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        chi = (abs(b - c) - 1) ** 2 / (b + c)
        h1 = stats.binom_test(int(x.sum()), n, 0.08, alternative="greater")
        h2 = stats.binom_test(int(y.sum()), n, 0.90, alternative="less")
        L.append(f"      {a:3d} deg: Shoe {x.mean():.3f}, Dress {y.mean():.3f}; McNemar chi2(1) = {chi:.1f}, "
                 f"{p_str(stats.chi2.sf(chi, 1))}; H1 Shoe > .08 {p_str(h1)}; H2 Dress < .90 {p_str(h2)}")
    x, y = d[f"dress_light_anchored_baseline_{coding}"], d[f"shoe_light_anchored_baseline_{coding}"]
    phi, p = stats.pearsonr(x, y)
    L.append(f"  H3  (exploratory) phi, White-Gold Dress x White-Pink Shoe at 0 deg = {phi:.3f}, {p_str(p)}")
    return L


def main():
    d = m.add_derived_columns(pd.read_csv(HERE.parent / "data" / "responses.csv"))
    L = ["Registered tests of Online1 (osf.io/h3n9e)",
         "alpha = .05 for H0; .0167 per rotation angle for the angle-wise tests, H1 and H2"]
    for name, df in [("All respondents (registered sample)", d),
                     ("Screen-passing respondents (sample of the paper)", d[d.color_vision_label == "normal"])]:
        for coding in ["raw", "recl"]:
            L += ["", f"{name}, n = {len(df)}, coding: {coding}"] + report(df, coding)
    text = "\n".join(L) + "\n"
    print(text)
    (HERE / "output" / "report_registered_tests.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
