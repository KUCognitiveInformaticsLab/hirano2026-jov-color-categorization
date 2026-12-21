"""Threshold estimator used by reliability.py: the same fit as Fig_CSP_DistributionAndSTD.py
(LogisticRegression, C = 1, 50 % point limited to the presented range), plus a vectorized version for bootstrapping.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

C_REG = 1.0


def fit_sklearn(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    lo, hi = x.min(), x.max()
    if len(np.unique(y)) < 2:
        return (hi if y[0] == 0 else lo), np.nan
    clf = LogisticRegression(C=C_REG)
    clf.fit(x.reshape(-1, 1), y)
    b1 = float(clf.coef_[0][0])
    thr = float(-clf.intercept_[0] / b1)
    return float(np.clip(thr, lo, hi)), b1


def fit_batched(x, Y, max_iter=200, tol=1e-10):
    x = np.asarray(x, float)
    Y = np.atleast_2d(np.asarray(Y, float))
    B, n = Y.shape
    lo, hi = x.min(), x.max()
    X = np.stack([np.ones(n), x], axis=1)

    beta = np.zeros((B, 2))
    p_bar = np.clip(Y.mean(axis=1), 1e-6, 1 - 1e-6)
    beta[:, 0] = np.log(p_bar / (1 - p_bar))

    P = np.array([[0.0, 0.0], [0.0, 1.0]])

    for _ in range(max_iter):
        eta = beta @ X.T
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        W = p * (1 - p) + 1e-12
        g = C_REG * np.einsum("ni,bn->bi", X, (Y - p)) - beta @ P
        H = C_REG * np.einsum("bn,ni,nj->bij", W, X, X) + P
        H[:, 0, 0] += 1e-12
        step = np.linalg.solve(H, g[..., None])[..., 0]
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    b0, b1 = beta[:, 0], beta[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        thr = -b0 / b1
    s = Y.sum(axis=1)
    thr = np.where(s == 0, hi, thr)
    thr = np.where(s == n, lo, thr)
    thr = np.where(np.isfinite(thr), thr, np.where(s > n / 2, lo, hi))
    return np.clip(thr, lo, hi), b1


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = np.repeat(np.linspace(-25, 25, 11), 3)
    bad = 0
    for trial in range(300):
        pt = 1 / (1 + np.exp(-(x - rng.uniform(-20, 20)) / rng.uniform(2, 12)))
        y = (rng.random(len(x)) < pt).astype(int)
        a, _ = fit_sklearn(x, y)
        b, _ = fit_batched(x, y[None])
        if abs(a - b[0]) > 1e-4:
            bad += 1
            if bad < 4:
                print(f"  mismatch: sklearn={a:.6f} batched={b[0]:.6f}")
    print(f"self-test: {300-bad}/300 agree to 1e-4")
