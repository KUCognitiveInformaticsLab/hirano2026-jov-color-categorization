"""Online1: all numbers reported for Online1 in Appendix D.

Input:  data/responses.csv (coding rules in online1_coding.py)
Outputs (analysis/output/):
    category_counts.csv    response counts per object x rotation; subset (Screen-passing / All) x coding (raw / recl)
                           columns: white_chromatic = darker-region chromatic, two_chromatic = opposing chromatic,
                           chromatic_dark = lighter-region chromatic, other
    retention_summary.csv  mean category retention (share of rotations answered with the same category as 0 deg)
    correlations.csv       Spearman rho between the coded 0-deg response and each rotation, bootstrap 95 % CI
                           (2,000 resamples; invalid_bootstrap = resamples with an undefined correlation)
    report.txt             the numbers quoted in the paper, for the primary sample and for all 400 respondents, including the Dress-Shoe correlation at 0 deg and the
                           rotated-image choices of the original White-Gold and Blue-Black choosers

Coding for correlations: -1 darker-region chromatic, 0 opposing chromatic, +1 lighter-region chromatic; Other dropped.
Run:  python online1_analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import online1_coding as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SEED = 20260908
N_BOOT = 2000


def ordinal(v, obj):
    return np.where(v == m.LIGHT_ANCHORED_POS[obj], -1, np.where(v == 2, 0, 1))


def main():
    OUT.mkdir(exist_ok=True)
    d = m.add_derived_columns(pd.read_csv(HERE.parent / "data" / "responses.csv"))
    subsets = [("Screen-passing", d[d.color_vision_label == "normal"]), ("All", d)]

    summary, frequencies = [], []
    for subset, df in subsets:
        for coding in ["raw", "recl"]:
            summary.append(dict(subset=subset, coding=coding, n=len(df),
                                dress=df[f"retention_dress_{coding}"].mean(), shoe=df[f"retention_shoe_{coding}"].mean()))
            for obj in ["dress", "shoe"]:
                for angle in [0, 90, 180, 270]:
                    pos = df[f"{obj}_rot{angle}_pos_{coding}"]
                    light = m.LIGHT_ANCHORED_POS[obj]
                    frequencies.append(dict(subset=subset, coding=coding, object=obj, angle=angle,
                                            white_chromatic=int((pos == light).sum()), two_chromatic=int((pos == 2).sum()),
                                            chromatic_dark=int(((pos >= 0) & (pos != light) & (pos != 2)).sum()),
                                            other=int((pos == -1).sum())))
    pd.DataFrame(summary).to_csv(OUT / "retention_summary.csv", index=False)
    pd.DataFrame(frequencies).to_csv(OUT / "category_counts.csv", index=False)

    corrs = []
    for subset, df in subsets:
        rng = np.random.default_rng(SEED)
        for obj in ["dress", "shoe"]:
            for angle in [90, 180, 270]:
                estimates = {}
                for coding in ["raw", "recl"]:
                    a = df[f"{obj}_rot0_pos_{coding}"].values
                    b = df[f"{obj}_rot{angle}_pos_{coding}"].values
                    valid = (a >= 0) & (b >= 0)
                    x, y = ordinal(a[valid], obj), ordinal(b[valid], obj)
                    estimates[coding] = (len(x), stats.spearmanr(x, y)[0])
                    if coding == "recl":
                        boot = []
                        for _ in range(N_BOOT):
                            ix = rng.integers(0, len(x), len(x))
                            if np.unique(x[ix]).size > 1 and np.unique(y[ix]).size > 1:
                                boot.append(stats.spearmanr(x[ix], y[ix])[0])
                        ci = np.percentile(boot, [2.5, 97.5])
                        invalid = N_BOOT - len(boot)
                corrs.append(dict(subset=subset, object=obj, angle=angle, n_raw=estimates["raw"][0],
                                  rho_raw=estimates["raw"][1], n_reclassified=estimates["recl"][0],
                                  rho_reclassified=estimates["recl"][1], ci_low=ci[0], ci_high=ci[1],
                                  invalid_bootstrap=invalid))
    corrs = pd.DataFrame(corrs)
    corrs.to_csv(OUT / "correlations.csv", index=False)

    lines = ["Online1 (Appendix D)", f"screen: {d.color_vision_label.value_counts().to_dict()}"]
    counts = pd.DataFrame(frequencies)
    for subset, p in subsets:
        lines += report_lines(subset, p, counts, pd.DataFrame(summary), corrs)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def report_lines(subset, p, counts, summary, corrs):
    label = "primary sample (screen-passing)" if subset == "Screen-passing" else "all respondents"
    lines = [f"--- {label}: n = {len(p)} ---"]
    wc = counts[(counts.subset == subset) & (counts.coding == "recl") & (counts.object == "dress")]
    lines.append("Dress darker-region chromatic (White-Gold type), % of the sample: " +
                 ", ".join(f"{r.angle} deg {100 * r.white_chromatic / len(p):.1f}" for _, r in wc.iterrows()))
    ret = summary[(summary.subset == subset) & (summary.coding == "recl")].iloc[0]
    lines.append(f"category retention: Dress {100 * ret.dress:.1f} %, Shoe {100 * ret.shoe:.1f} %")
    c = corrs[corrs.subset == subset]
    lines.append("rho(0 deg, rotated): " + ", ".join(
        f"{r.object} {r.angle} {r.rho_reclassified:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] (invalid {r.invalid_bootstrap})"
        for _, r in c.iterrows()))

    a, b = p["dress_rot0_pos_recl"].values, p["shoe_rot0_pos_recl"].values
    ok = (a >= 0) & (b >= 0)
    x, y = ordinal(a[ok], "dress"), ordinal(b[ok], "shoe")
    rho = stats.spearmanr(x, y)[0]
    rng = np.random.default_rng(SEED)
    boot = [stats.spearmanr(x[ix], y[ix])[0] for ix in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    lines.append(f"Dress 0 deg vs Shoe 0 deg: n = {len(x)}, rho = {rho:.4f}, 95% CI [{lo:.4f}, {hi:.4f}]")

    base = ordinal(p["dress_rot0_pos_recl"].values, "dress")
    base_ok = p["dress_rot0_pos_recl"].values >= 0
    for angle in [90, 180, 270]:
        r = p[f"dress_rot{angle}_pos_recl"].values
        rot = np.where(r >= 0, ordinal(r, "dress"), 99)
        share = {name: 100 * np.mean(rot[base_ok & (base == val)] == 0)
                 for name, val in [("White-Gold", -1), ("Blue-Black", 1)]}
        lines.append(f"Dress {angle} deg, % choosing the opposing-chromatic option (Other on the rotated image kept "
                     f"in the denominator): " + "; ".join(f"original {k}: {v:.1f}%" for k, v in share.items()))
    return lines


if __name__ == "__main__":
    main()
