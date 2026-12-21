"""Figure 10: Spearman correlations of the boundary midpoints between objects within each hue axis (a-f)
and their average (g). Option --no-fisher averages without Fisher's z.
Output: output/IndividualDiff_WithinHue/ (heat maps, correlation_summary.txt)
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    OBJE_LIST, HUE_LIST, SUB_LIST, OBJE_NAME_LIST,
    N_BOOTSTRAP_CORR, SAMPLE_SIZE, RANDOM_SEED,
    ensure_output_dirs, savefig, output_path,
    build_csp_dc_dict,
    mean_corr_matrices, mean_corr_from_matrix,
)

np.random.seed(RANDOM_SEED)


def compute_correlation_matrix(cs_dict):
    rows = []
    for sub in SUB_LIST:
        for obje in OBJE_LIST:
            for hue in HUE_LIST:
                rows.append({
                    "subject": sub,
                    "obje": obje,
                    "hue": hue,
                    "csp": cs_dict[f"{obje}_{hue}_{sub}"],
                })
    df = pd.DataFrame(rows)

    cond_dict = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            key = f"{obje}_{hue}"
            cond_dict[key] = list(
                df[(df["obje"] == obje) & (df["hue"] == hue)]["csp"]
            )

    cond_df = pd.DataFrame(cond_dict)

    corr = pd.DataFrame(index=cond_df.columns, columns=cond_df.columns, dtype=float)
    for c1 in cond_df.columns:
        for c2 in cond_df.columns:
            corr.loc[c1, c2] = cond_df[c1].corr(cond_df[c2], "spearman")

    return corr


def main():
    parser = argparse.ArgumentParser(description="Fig10: Correlation within hue")
    parser.add_argument("--no-fisher", action="store_true",
                        help="Disable Fisher's z-transform for averaging correlations")
    args = parser.parse_args()
    use_fisher = not args.no_fisher

    ensure_output_dirs()

    print("Loading ΔC* CSP data ...")
    cs_dict, _, _ = build_csp_dc_dict()

    corr_matrix = compute_correlation_matrix(cs_dict)

    col_by_hue = []
    for hue in HUE_LIST:
        for obje in OBJE_LIST:
            col_by_hue.append(f"{obje}_{hue}")
    corr_hue = corr_matrix.reindex(index=col_by_hue, columns=col_by_hue)

    fisher_label = "Fisher z-transform" if use_fisher else "arithmetic mean"
    print(f"Figure 10: Correlation within hue (averaging: {fisher_label})")

    print("  Individual hue heatmaps ...")
    mask = np.triu(np.ones((5, 5), dtype=bool), k=1)

    summary_lines = []
    summary_lines.append(f"Correlation Within Hue — Summary (CSP in ΔC* units)")
    summary_lines.append(f"Averaging method: {fisher_label}")
    summary_lines.append(f"N subjects: {len(SUB_LIST)}")
    summary_lines.append("")

    for i, hue in enumerate(HUE_LIST):
        block = np.array(corr_hue.iloc[i * 5:(i + 1) * 5, i * 5:(i + 1) * 5])
        mean_corr = mean_corr_from_matrix(block, use_fisher=use_fisher)
        print(f"  Hue {hue}: mean r = {mean_corr:.4f}")
        summary_lines.append(f"Hue {hue:>3d}: mean r = {mean_corr:.4f}")

        fig = plt.figure(figsize=(5.5, 5))
        sns.heatmap(
            pd.DataFrame(block, index=OBJE_NAME_LIST, columns=OBJE_NAME_LIST),
            mask=mask, annot=True, cmap="coolwarm",
            vmax=1, vmin=-1, cbar=False, annot_kws={"fontsize": 15})
        plt.xticks([0.5, 1.5, 2.5, 3.5, 4.5], OBJE_NAME_LIST, rotation=0, fontsize=18)
        plt.yticks([0.5, 1.5, 2.5, 3.5, 4.5], OBJE_NAME_LIST, rotation=0, fontsize=18)
        plt.tight_layout()

        label = chr(ord("a") + i)
        savefig(fig, "IndividualDiff_WithinHue", f"heatmap_{label}_hue{hue}")
        plt.close(fig)

    print("  Average across hues ...")
    hue_blocks = [
        np.array(corr_hue.iloc[i * 5:(i + 1) * 5, i * 5:(i + 1) * 5])
        for i in range(6)
    ]
    obje_corr = mean_corr_matrices(hue_blocks, use_fisher=use_fisher)

    mean_all_hue = mean_corr_from_matrix(obje_corr, use_fisher=use_fisher)
    print(f"  All-hue mean r = {mean_all_hue:.4f}")
    summary_lines.append("")
    summary_lines.append(f"All-hue average: mean r = {mean_all_hue:.4f}")

    fig = plt.figure(figsize=(4.5, 4))
    sns.heatmap(pd.DataFrame(obje_corr, index=OBJE_NAME_LIST, columns=OBJE_NAME_LIST),
                mask=mask, annot=True, cmap="coolwarm", vmax=1, vmin=-1,
                annot_kws={"fontsize": 12})
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    savefig(fig, "IndividualDiff_WithinHue", "heatmap_average")
    plt.close(fig)

    print("  Illustration: CSP distribution at 0° across objects ...")
    hue_illus = 0

    all_dc_vals = [v for v in cs_dict.values() if not np.isnan(v)]
    xmin_illus = min(all_dc_vals) - 3
    xmax_illus = max(all_dc_vals) + 3

    n_obje = len(OBJE_LIST)
    fig_illus = plt.figure(figsize=(10, 3))
    ax_illus = fig_illus.gca()
    ypos_illus = (n_obje - 1) - np.arange(n_obje)
    jitter = 0.10
    means, sds = [], []
    for y, obje in zip(ypos_illus, OBJE_LIST):
        v = np.array([cs_dict[f"{obje}_{hue_illus}_{sub}"] for sub in SUB_LIST])
        v = v[~np.isnan(v)]
        ax_illus.scatter(v, np.full(len(v), y) + np.random.uniform(-jitter, jitter, len(v)),
                          s=30, color="black", alpha=.45, lw=0, zorder=2)
        means.append(np.nanmean(v)); sds.append(np.nanstd(v))
    means, sds = np.array(means), np.array(sds)
    ax_illus.plot(means, ypos_illus, color="black", lw=2.5, alpha=.8, zorder=3)
    ax_illus.hlines(y=ypos_illus, xmin=means - sds, xmax=means + sds,
                     color="black", lw=4, alpha=.55, zorder=999)
    ax_illus.scatter(means - sds, ypos_illus, color="black", s=50, zorder=1000)
    ax_illus.scatter(means + sds, ypos_illus, color="black", s=50, zorder=1000)
    ax_illus.scatter(means, ypos_illus, color="black", s=180, zorder=1001)

    plt.axvline(x=0, color="gray", linestyle="--", alpha=0.4, lw=1)
    plt.xlabel(r"$C^{*}_{\mathrm{mid}}$ (achromatic boundary midpoint)", fontsize=25)
    plt.ylabel("Object", fontsize=25)
    plt.xlim([xmin_illus, xmax_illus])
    plt.yticks(
        (n_obje - 1) - np.arange(n_obje),
        OBJE_NAME_LIST, fontsize=20)
    plt.tick_params(labelsize=15)
    import pylab
    pylab.box(False)
    plt.grid(alpha=0.3, zorder=1)
    plt.tight_layout()
    savefig(fig_illus, "IndividualDiff_WithinHue", "csp_distribution_hue0")
    plt.close(fig_illus)

    print("  Bootstrap CI (2000 resamples) ...")
    np.random.seed(RANDOM_SEED)
    n = N_BOOTSTRAP_CORR
    corr_allhue_list = []

    for _ in range(n):
        sampled = np.random.choice(SUB_LIST, SAMPLE_SIZE, replace=True)

        cond_dict = {}
        for obje in OBJE_LIST:
            for hue in HUE_LIST:
                cond_dict[f"{obje}_{hue}"] = [cs_dict[f"{obje}_{hue}_{s}"] for s in sampled]

        cond_df = pd.DataFrame(cond_dict)
        boot_corr = pd.DataFrame(index=cond_df.columns, columns=cond_df.columns, dtype=float)
        for c1 in cond_df.columns:
            for c2 in cond_df.columns:
                boot_corr.loc[c1, c2] = cond_df[c1].corr(cond_df[c2], "spearman")

        boot_hue = boot_corr.reindex(index=col_by_hue, columns=col_by_hue)
        boot_blocks = [
            np.array(boot_hue.iloc[i * 5:(i + 1) * 5, i * 5:(i + 1) * 5])
            for i in range(6)
        ]
        obje_corr_boot = mean_corr_matrices(boot_blocks, use_fisher=use_fisher)
        corr_allhue_list.append(mean_corr_from_matrix(obje_corr_boot, use_fisher=use_fisher))

    boot_mean = np.mean(corr_allhue_list)
    boot_lo = np.percentile(corr_allhue_list, 2.5)
    boot_hi = np.percentile(corr_allhue_list, 97.5)
    print(f"  All-hue mean r: mean={boot_mean:.4f}")
    print(f"    2.5%: {boot_lo:.4f}")
    print(f"   97.5%: {boot_hi:.4f}")

    summary_lines.append("")
    summary_lines.append(f"Bootstrap ({n} resamples):")
    summary_lines.append(f"  All-hue mean r = {boot_mean:.4f}")
    summary_lines.append(f"  95% CI = [{boot_lo:.4f}, {boot_hi:.4f}]")

    summary_path = output_path("IndividualDiff_WithinHue", "correlation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    print(f"  Summary saved: IndividualDiff_WithinHue/correlation_summary.txt")

    print("Done.")


if __name__ == "__main__":
    main()
