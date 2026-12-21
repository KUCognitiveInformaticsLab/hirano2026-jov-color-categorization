"""Appendix B: Spearman correlation between the Dress and Shoe responses at the quasi-original stimuli
(Dress 253 deg, chroma shift +2; Shoe 180 deg, +3), with a bootstrap 95 % CI. Printed to the console.
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats

import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, SCRIPT_DIR)

from config import SUB_LIST, DATA_DIR, RANDOM_SEED

QUASI_DRESS_HUE   = 250
QUASI_DRESS_ALPHA = 10
QUASI_SHOE_HUE    = 180
QUASI_SHOE_ALPHA  = 15
N_BOOT            = 10000


def load_all_trials():
    frames = []
    for sub in SUB_LIST:
        path = glob.glob(f"{DATA_DIR}/{sub}*.csv")[0]
        df = pd.read_csv(path)
        df["SubID"] = sub
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def mean_combined_score(trials_df, obje, hue, alpha):
    sub_df = trials_df[
        (trials_df["obje"]  == obje) &
        (trials_df["hue"]   == hue)  &
        (trials_df["alpha"] == alpha)
    ]
    scores = []
    for sub in SUB_LIST:
        rows = sub_df[sub_df["SubID"] == sub]
        light = (-rows["Answer_light"].dropna()).mean()
        dark  = (-rows["Answer_dark"].dropna()).mean()
        scores.append((light + dark) / 2)
    return np.array(scores)


def main():
    np.random.seed(RANDOM_SEED)

    print("Loading trial data ...")
    trials = load_all_trials()
    print(f"  N subjects = {len(SUB_LIST)}")

    dress_scores = mean_combined_score(
        trials, "dress", QUASI_DRESS_HUE, QUASI_DRESS_ALPHA)
    shoe_scores  = mean_combined_score(
        trials, "shoe",  QUASI_SHOE_HUE,  QUASI_SHOE_ALPHA)

    print(f"\nDress quasi-original (hue={QUASI_DRESS_HUE}°, cs=+2): "
          f"mean={dress_scores.mean():.3f}, sd={dress_scores.std():.3f}")
    print(f"Shoe  quasi-original (hue={QUASI_SHOE_HUE}°,  cs=+3): "
          f"mean={shoe_scores.mean():.3f},  sd={shoe_scores.std():.3f}")

    rho, p = stats.spearmanr(dress_scores, shoe_scores)
    print(f"\nSpearman rho = {rho:.3f},  p = {p:.4f}")

    rng = np.random.default_rng(RANDOM_SEED)
    n   = len(dress_scores)
    boot_r = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        br, _ = stats.spearmanr(dress_scores[idx], shoe_scores[idx])
        boot_r.append(br)
    ci_lo, ci_hi = np.percentile(boot_r, [2.5, 97.5])
    print(f"95% CI       = [{ci_lo:.3f}, {ci_hi:.3f}]  (bootstrap, {N_BOOT} resamples)")

    print("\n--- Value reported in paper ---")
    print(f"  rho = {rho:.3f}, 95% CI [{ci_lo:.3f}, {ci_hi:.3f}], p = {p:.3f}, N = {n}")


if __name__ == "__main__":
    main()
