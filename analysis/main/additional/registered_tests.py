"""Laboratory experiment: the tests as registered (https://osf.io/tsnhr/), for comparison with the analyses of the paper.
See docs/PREREGISTRATION_DEVIATIONS.md.

- Bayesian logistic fit of each target: uniform prior on the threshold, half-normal(0, 1) prior on the slope.
  Trials with the third response category (lighter target: negative color; darker target: positive color) are excluded.
- 4,000 bootstrap samples of observers; the thresholds of each sample are drawn from the posteriors.
- Test A: variance of the midpoints averaged over the six hue axes, each real object vs control (alpha = .0125).
- Test B: variance at 70 and 250 deg vs 0, 120, 180 and 300 deg, normalized within each object (alpha = .05).

Choices the registration leaves open: the threshold prior covers the presented range of the target; the slope is per
measured C* unit; the posterior is computed on a grid instead of by MCMC; "normalized between objects" is taken as
division by the object's mean variance over hue axes; Test B is given with and without the control.
The line "without Dress" was not registered; it shows how far Test B depends on the Dress.
Output: output/report_registered_tests.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from config import DATA_DIR, HUE_LIST, OBJE_LIST, SUB_LIST, build_alpha_to_chroma_maps

OUT = os.path.join(HERE, "output")
SEED = 42
N_BOOT = 4000
SLOPES = np.linspace(0.005, 3, 200)
N_THR = 300


def threshold_posterior(x, y, lo, hi):
    """Grid of thresholds and their marginal posterior probabilities (trials pooled by stimulus level)."""
    thr = np.linspace(lo, hi, N_THR)
    x, level = np.unique(x, return_inverse=True)
    n, k = np.bincount(level), np.bincount(level, weights=y)
    eta = SLOPES[None, :, None] * (x[None, None, :] - thr[:, None, None])
    logp = (k * eta - n * np.logaddexp(0, eta)).sum(-1) - 0.5 * SLOPES[None, :] ** 2
    p = np.exp(logp - logp.max()).sum(1)
    return thr, p / p.sum()


def fit_all():
    maps = build_alpha_to_chroma_maps()
    shape = (len(SUB_LIST), len(OBJE_LIST), len(HUE_LIST), 2, N_THR)
    grid, prob = np.zeros(shape), np.zeros(shape)
    for i, s in enumerate(SUB_LIST):
        d = pd.read_csv(os.path.join(DATA_DIR, f"{s}.csv"), encoding="utf-8-sig")
        d = d[d["Answer_light"].notna() & d["Answer_dark"].notna() & d["alpha"].notna()]
        for j, o in enumerate(OBJE_LIST):
            for k, h in enumerate(HUE_LIST):
                g = d[(d["obje"] == o) & (d["hue"] == h)]
                a = g["alpha"].values.astype(float)
                light, dark = -g["Answer_light"].values, -g["Answer_dark"].values  # +1 positive, 0 achromatic, -1 negative
                for t, (target, r, y, keep) in enumerate([
                        ("lighter", light, light == 1, light != -1),
                        ("darker", dark, dark != -1, dark != 1)]):
                    x = maps[(o, h, target)](a)
                    grid[i, j, k, t], prob[i, j, k, t] = threshold_posterior(
                        x[keep], y[keep].astype(float), x.min(), x.max())
    return grid, prob


def main():
    grid, prob = fit_all()
    mean_mid = (grid * prob).sum(-1).mean(-1)            # observers x objects x hue axes
    cdf = prob.cumsum(-1)
    rng = np.random.default_rng(SEED)
    n = len(SUB_LIST)
    sample = rng.integers(0, n, (N_BOOT, n))
    drawn = np.zeros((N_BOOT, n) + cdf.shape[1:4])
    for i in range(n):
        rows = np.nonzero(sample == i)
        for j, k, t in np.ndindex(cdf.shape[1:4]):
            idx = np.searchsorted(cdf[i, j, k, t], rng.random(len(rows[0])))
            drawn[rows[0], rows[1], j, k, t] = grid[i, j, k, t, np.minimum(idx, N_THR - 1)]
    V = drawn.mean(-1).var(1, ddof=1)                    # samples x objects x hue axes

    L = ["Registered tests of the laboratory experiment (osf.io/tsnhr)",
         f"{n} observers, {N_BOOT} bootstrap samples, seed {SEED}", "",
         "Between-observer variance of the posterior-mean midpoints (C* units squared), hue axes "
         + ", ".join(map(str, HUE_LIST))]
    obs = mean_mid.var(0, ddof=1)
    for j, o in enumerate(OBJE_LIST):
        L.append(f"  {o:8s}" + "".join(f"{v:9.2f}" for v in obs[j]) + f"   mean {obs[j].mean():7.2f}")

    L += ["", "Test A: share of samples with mean variance (object) <= mean variance (control); alpha = .0125"]
    c = OBJE_LIST.index("control")
    for j, o in enumerate(OBJE_LIST):
        if j != c:
            L.append(f"  {o:8s}{(V[:, j].mean(-1) <= V[:, c].mean(-1)).mean():.4f}")

    day = [HUE_LIST.index(h) for h in (70, 250)]
    other = [HUE_LIST.index(h) for h in (0, 120, 180, 300)]
    L += ["", "Test B: normalized variance at 70 and 250 deg minus the other axes; share of samples <= 0; alpha = .05"]

    def contrast(v, objs):
        v = v[..., objs, :]
        v = (v / v.mean(-1, keepdims=True)).mean(-2)
        return v[..., day].mean(-1) - v[..., other].mean(-1)

    for name, objs in [("all five conditions", list(range(len(OBJE_LIST)))),
                       ("four real objects", [j for j in range(len(OBJE_LIST)) if j != c]),
                       ("without Dress (added)", [j for j, o in enumerate(OBJE_LIST) if o not in ("dress", "control")])]:
        boot = contrast(V, objs)
        L.append(f"  {name:22s} estimate {contrast(obs, objs):+.3f}   share <= 0: {(boot <= 0).mean():.4f}")
    text = "\n".join(L) + "\n"
    print(text)
    with open(os.path.join(OUT, "report_registered_tests.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
