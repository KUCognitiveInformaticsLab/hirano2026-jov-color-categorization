"""Online2: all numbers reported for Online2 in Appendix D.

Inputs
    data/participants.csv   screening answer of each respondent
    data/responses.csv      option chosen for each of the seven images, free text for Other, coded response
    ../online1/analysis/output/category_counts.csv   (written by online1/analysis/online1_analysis.py)
    ../../data/main/participants.csv        reported colors of the original dress (laboratory; the 27 analyzed participants)

Outputs (analysis/output/)
    screening.csv              screen-passing counts
    category_counts.csv        response counts per image: sample (primary / all) x coding (raw / coded)
    crosstab_original_253.csv  original-image response x response to the 253 deg stimulus (primary, coded)
    crosstab_original_253_rho.csv  its Spearman rho with bootstrap 95 % CI
    crosshue_correlations.csv  Spearman rho between the six stimuli (primary, coded)
    original_between_studies.csv  White-Gold type share for the original image: Lab, Online1, Online2
    report.txt                 the numbers quoted in the paper

Response codes: WC darker-region chromatic (White-Gold type), CD lighter-region chromatic (Blue-Black type),
CC opposing chromatic (Blue-Brown type), AA both achromatic (only after coding free text), OTHER,
EXCLUDED (free text that names no color pair; dropped from the denominators).

Run:  python online2_analysis.py
"""
import itertools
import math
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
OUT = HERE / "output"
STIMULI = ["original", "h000", "h070", "h120", "h180", "h250", "h300"]
CODES_RAW = ["WC", "CD", "CC", "OTHER"]
CODES = ["WC", "CD", "CC", "AA", "OTHER"]
CORRECT = "247351"
ACCEPTED_FORMATS = {"24,73,51", "247351##"}
N_BOOT = 2000


def normalize(answer):
    return "".join(c for c in unicodedata.normalize("NFKC", answer) if not c.isspace())


def wilson(k, n):
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (k / n + z * z / (2 * n)) / den
    half = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else max(0.0, center - half), 1.0 if k == n else min(1.0, center + half))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def screening(participants):
    answer = participants.screen_answer.map(normalize)
    participants["screen_pass"] = (answer == CORRECT) | answer.isin(ACCEPTED_FORMATS)
    return pd.DataFrame([
        dict(item="submitted", count=len(participants)),
        dict(item="passed (exact answer)", count=int((answer == CORRECT).sum())),
        dict(item="passed (same digits in another format)", count=int(answer.isin(ACCEPTED_FORMATS).sum())),
        dict(item="primary sample", count=int(participants.screen_pass.sum())),
    ])


def category_counts(responses):
    rows = []
    for sample, data in [("primary", responses[responses.screen_pass]), ("all", responses)]:
        for coding, column, codes in [("raw", "option", CODES_RAW), ("coded", "coded", CODES)]:
            for sid in STIMULI:
                block = data[(data.stimulus_id == sid) & (data[column] != "EXCLUDED")]
                n = len(block)
                for code in codes:
                    k = int((block[column] == code).sum())
                    lo, hi = wilson(k, n)
                    rows.append(dict(sample=sample, coding=coding, stimulus_id=sid, hue_deg=block.hue_deg.iloc[0],
                                     code=code, count=k, n=n, proportion=k / n, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def crosstab_253(responses):
    wide = responses[responses.screen_pass].pivot(index="participant_id", columns="stimulus_id", values="coded")
    wide = wide[(wide.original != "EXCLUDED") & (wide.h250 != "EXCLUDED")]
    rows, cols = ["WC", "CC", "CD"], ["WC", "CC", "CD", "OTHER"]
    table = np.zeros((3, 4), int)
    for o, s in zip(wide.original, wide.h250):
        if o in rows:
            table[rows.index(o), cols.index(s if s in cols else "OTHER")] += 1
    score_original, score_stimulus = {"WC": 0, "CD": 1}, {"WC": -0.5, "CC": 0.0, "CD": 0.5}
    pairs = []
    for i, o in enumerate(rows):
        for j, s in enumerate(cols):
            if o in score_original and s in score_stimulus:
                pairs += [(score_original[o], score_stimulus[s])] * table[i, j]
    a = np.array(pairs)
    rho = spearmanr(a[:, 0], a[:, 1])[0]
    rng = np.random.default_rng(0)
    boot = [spearmanr(a[k, 0], a[k, 1])[0] for k in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    df = pd.DataFrame(table, index=pd.Index(rows, name="original"), columns=cols)
    return df, dict(rho=rho, ci_low=lo, ci_high=hi, n=len(a))


def crosshue(responses):
    d = responses[responses.screen_pass & (responses.stimulus_id != "original")].copy()
    d["y"] = d.coded.map({"WC": -1, "CC": 0, "CD": 1})
    d["hue"] = d.hue_deg.astype(int)
    w = d.pivot(index="participant_id", columns="hue", values="y")
    pairs = list(itertools.combinations(list(w.columns), 2))

    def rho(df, a, b):
        m = df[[a, b]].dropna()
        return spearmanr(m[a], m[b])[0] if m[a].nunique() > 1 and m[b].nunique() > 1 else np.nan

    rows = [dict(hue_a=a, hue_b=b, rho=rho(w, a, b), n=int(w[[a, b]].dropna().shape[0])) for a, b in pairs]
    rng = np.random.default_rng(0)
    ids = w.index.values
    boot = [np.nanmean([rho(s, a, b) for a, b in pairs]) for s in (w.loc[rng.choice(ids, len(ids))] for _ in range(N_BOOT))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    df = pd.DataFrame(rows)
    return df, dict(mean=df.rho.mean(), ci_low=lo, ci_high=hi, min=df.rho.min(), max=df.rho.max(), n=len(w))


def between_studies(counts):
    sys.path.insert(0, str(REPO / "analysis/main"))
    from config import SUB_LIST
    lab = read(REPO / "data/main/participants.csv")
    lab = lab[lab.SubID.isin(SUB_LIST)].dress_type.value_counts()
    online1 = read(REPO / "online/online1/analysis/output/category_counts.csv")
    o1 = online1[(online1.object == "dress") & (online1.angle == "0") & (online1.subset == "Screen-passing")
                 & (online1.coding != "raw")].iloc[0]
    o1_n = sum(int(o1[k]) for k in ["white_chromatic", "chromatic_dark", "two_chromatic", "other"])
    rows = [dict(study="Lab", background="present", count=int(lab.get("WG", 0)), n=int(lab.sum())),
            dict(study="Online1", background="present", count=int(o1.white_chromatic), n=o1_n)]
    for coding in ["raw", "coded"]:
        b = counts[(counts["sample"] == "primary") & (counts.coding == coding) & (counts.stimulus_id == "original")
                   & (counts.code == "WC")].iloc[0]
        rows.append(dict(study=f"Online2 ({coding})", background="removed (black)", count=b["count"], n=b.n))
    df = pd.DataFrame(rows)
    df["proportion"] = df["count"] / df.n
    return df


def main():
    OUT.mkdir(exist_ok=True)
    participants = read(STUDY / "data/participants.csv")
    responses = read(STUDY / "data/responses.csv")
    screen = screening(participants)
    responses = responses.merge(participants[["participant_id", "screen_pass"]], on="participant_id")
    counts = category_counts(responses)
    table, st = crosstab_253(responses)
    corr, ch = crosshue(responses)
    between = between_studies(counts)

    screen.to_csv(OUT / "screening.csv", index=False)
    counts.to_csv(OUT / "category_counts.csv", index=False)
    table.to_csv(OUT / "crosstab_original_253.csv")
    pd.DataFrame([st]).to_csv(OUT / "crosstab_original_253_rho.csv", index=False)
    corr.to_csv(OUT / "crosshue_correlations.csv", index=False)
    between.to_csv(OUT / "original_between_studies.csv", index=False)

    wc = counts[(counts["sample"] == "primary") & (counts.coding == "raw") & (counts.code == "WC")
                & (counts.stimulus_id != "original")].proportion
    n_coded = counts[(counts["sample"] == "primary") & (counts.coding == "coded") & (counts.code == "WC")]
    lines = [
        "Online2 (Appendix D)",
        f"screen: {screen.set_index('item')['count'].to_dict()}",
        f"original vs 253 deg (coded): rho = {st['rho']:.4f} [{st['ci_low']:.4f}, {st['ci_high']:.4f}], n = {st['n']}",
        "White-Gold type for the original image: " + ", ".join(
            f"{r.study} {100 * r.proportion:.1f} % ({r['count']}/{r.n})" for _, r in between.iterrows()),
        f"White-Gold type across the six stimuli (raw, primary): {100 * wc.min():.2f} - {100 * wc.max():.2f} %",
        "coded n per image (primary): " + ", ".join(f"{r.stimulus_id} {r.n}" for _, r in n_coded.iterrows()),
        f"cross-hue rho: {ch['min']:.2f} - {ch['max']:.2f}, mean {ch['mean']:.3f} [{ch['ci_low']:.3f}, {ch['ci_high']:.3f}], "
        f"n = {ch['n']} respondents, {corr.n.min()}-{corr.n.max()} per pair",
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
