"""Results (measurement noise): simulation of the design, giving the ratio of the bootstrap error variance to the
true error variance (about 2/3) and the effect of clamping on the variance decomposition.
Output: output/report_sim_variance_decomposition.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from config import build_alpha_to_chroma_maps
from estimator import fit_batched

SEED = 42
N_SUB = 27
N_SIM = 200
N_BOOT = 300
N_REP_ORACLE = 300
M0, D0, D_SD = 3.0, 14.0, 2.0
K0 = 1.0
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)


def grids():
    m = build_alpha_to_chroma_maps()
    a = np.arange(-25, 26, 5)
    xL = m[("dress", 120, "lighter")](a).astype(float)
    xD = m[("dress", 120, "darker")](a).astype(float)
    stepL, stepD = np.mean(np.diff(xL)), np.mean(np.diff(xD))
    xLw = xL[0] + stepL * np.arange(-12, 23)
    xDw = xD[0] + stepD * np.arange(-12, 23)
    return (xL, xD), (xLw, xDw)


def sample_mid(rng, mu, d, k, xL, xD, reps, B=None):
    tL, tD = mu + d, mu - d
    xl = np.repeat(xL, reps)
    xd = np.repeat(xD, reps)
    yL = (rng.random(xl.size) < 1 / (1 + np.exp(-k * (xl - tL)))).astype(float)
    yD = (rng.random(xd.size) < 1 / (1 + np.exp(-k * (xd - tD)))).astype(float)
    eL, _ = fit_batched(xl, yL[None])
    eD, _ = fit_batched(xd, yD[None])
    mid = (eL[0] + eD[0]) / 2
    if B is None:
        return mid
    nlev = len(xL)
    idx = rng.integers(0, reps, size=(B, nlev, reps))
    base = (np.arange(nlev) * reps)[None, :, None]
    flat = (base + idx).reshape(B, -1)
    bL, _ = fit_batched(xl, yL[flat])
    bD, _ = fit_batched(xd, yD[flat])
    return mid, float(((bL + bD) / 2).var(ddof=1))


def oracle_err_var(rng, mu, d, k, xL, xD, reps):
    tL, tD = mu + d, mu - d
    xl = np.repeat(xL, reps)
    xd = np.repeat(xD, reps)
    pL = 1 / (1 + np.exp(-k * (xl - tL)))
    pD = 1 / (1 + np.exp(-k * (xd - tD)))
    YL = (rng.random((N_REP_ORACLE, xl.size)) < pL).astype(float)
    YD = (rng.random((N_REP_ORACLE, xd.size)) < pD).astype(float)
    eL, _ = fit_batched(xl, YL)
    eD, _ = fit_batched(xd, YD)
    m = (eL + eD) / 2
    return float(m.var(ddof=1)), float(m.mean() - mu)


def scenario(rng, name, grid, sd_true, sigma_k, k_mu_coupling=0.0, reps=3):
    xL, xD = grid
    rows = []
    for _ in range(N_SIM):
        mu = rng.normal(M0, sd_true, N_SUB)
        d = rng.normal(D0, D_SD, N_SUB)
        lk = rng.normal(0, sigma_k, N_SUB) if sigma_k > 0 else np.zeros(N_SUB)
        lk = lk - k_mu_coupling * np.abs(mu - M0) / max(sd_true, 1e-9)
        k = K0 * np.exp(lk)
        est, se2, orc, bias = [], [], [], []
        for i in range(N_SUB):
            m, v = sample_mid(rng, mu[i], d[i], k[i], xL, xD, reps, N_BOOT)
            ov, b = oracle_err_var(rng, mu[i], d[i], k[i], xL, xD, reps) \
                if _ < 20 else (np.nan, np.nan)
            est.append(m); se2.append(v); orc.append(ov); bias.append(b)
        est, se2 = np.array(est), np.array(se2)
        v_obs = est.var(ddof=1)
        v_true_real = mu.var(ddof=1)
        rows.append((np.sqrt(v_true_real), np.sqrt(v_obs),
                     np.sqrt(se2.mean()), np.nanmean(orc) ** 0.5
                     if np.isfinite(np.nanmean(orc)) else np.nan,
                     np.sqrt(max(v_obs - se2.mean(), 0)),
                     np.nanmean(bias) if np.isfinite(np.nanmean(bias)) else np.nan,
                     v_true_real / v_obs))
    R = np.array(rows, float)
    med_se = None
    return name, R


def summarize(name, R, sd_target):
    tr, ob, bs, orc, est, bias, _ = R.T
    sf_true = tr ** 2 / ob ** 2
    sf_est = est ** 2 / ob ** 2
    return (f"{name:<44}"
            f" true={np.mean(tr):5.2f}"
            f" obs={np.mean(ob):5.2f}"
            f" est_true={np.mean(est):5.2f}"
            f" (bias {np.mean(est-tr):+5.2f}, sd {np.std(est-tr):4.2f})"
            f" rootmeanSE2_boot={np.mean(bs):4.2f}"
            f" oracle={np.nanmean(orc):4.2f}"
            f" SF_true={np.mean(sf_true):.3f} SF_est={np.mean(sf_est):.3f}")


def main():
    rng = np.random.default_rng(SEED)
    (gr, gw) = grids()
    L = []
    A = L.append
    A("=" * 100)
    A("SIMULATION OF  SD_obs^2 = SD_true^2 + mean(SE_i^2)   (seed 42)")
    A("=" * 100)
    A(f"N_SUB={N_SUB}, N_SIM={N_SIM}, N_BOOT={N_BOOT}, 3 repeats x 11 levels "
      f"(wide grid: 35 levels),")
    A(f"M0={M0}, half separation ~ N({D0},{D_SD}), K0={K0} per C* unit")
    A("columns: mean over data sets of the realised SD of true midpoints, the observed SD,")
    A("the estimated SD_true, bias of the estimate, root mean bootstrap SE^2, oracle")
    A("(true) root mean error variance (first 20 data sets), and signal fractions.\n")

    specs = [
        ("S0 wide grid, common slope", gw, 6.0, 0.0, 0.0),
        ("S1 wide grid, heterogeneous slopes (sigma_logk=0.5)", gw, 6.0, 0.5, 0.0),
        ("S1b wide grid, strongly heterogeneous (sigma_logk=1.0)", gw, 6.0, 1.0, 0.0),
        ("S2 wide grid, slope shallower at extreme mu", gw, 6.0, 0.5, 0.4),
        ("S3a real grid, SD_true=2.3 (control-like)", gr, 2.3, 0.5, 0.0),
        ("S3b real grid, SD_true=4.8 (plate/chair-like)", gr, 4.8, 0.5, 0.0),
        ("S3c real grid, SD_true=9.0 (Dress/Shoe-like)", gr, 9.0, 0.5, 0.0),
    ]
    for name, grid, sdt, sk, cp in specs:
        n, R = scenario(rng, name, grid, sdt, sk, cp)
        A(summarize(n, R, sdt))
        print(summarize(n, R, sdt), flush=True)

    A("\nReading guide")
    A("  est_true ~ true      : the decomposition recovers SD_true.")
    A("  root mean SE2_boot vs oracle : bias of the bootstrap error variance.")
    A("  Heterogeneous slopes (S1, S1b, S2) change SE_i across observers but not")
    A("  the validity of the decomposition, because only mean(SE_i^2) enters.")
    txt = "\n".join(L)
    with open(os.path.join(OUT, "report_sim_variance_decomposition.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
