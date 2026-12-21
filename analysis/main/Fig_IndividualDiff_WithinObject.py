"""Figure 11: Spearman correlations of the boundary midpoints between hue axes within each object, the
real-object average, and correlation vs hue difference. Option --no-fisher averages without Fisher's z.
Output: output/IndividualDiff_WithinObject/ (heat maps, scatter plots, correlation_summary.txt)
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pylab
import seaborn as sns

from config import (
    OBJE_LIST, HUE_LIST, SUB_LIST, OBJE_NAME_LIST,
    N_BOOTSTRAP_CORR, SAMPLE_SIZE, RANDOM_SEED,
    ensure_output_dirs, savefig, output_path,
    build_csp_dc_dict,
    mean_corr_matrices, mean_corr_from_matrix,
)

np.random.seed(RANDOM_SEED)

HUE_LABELS = ["0", "72", "119", "180", "253", "299"]


def compute_correlation_matrix(cs_dict):
    cond_dict = {}
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            key = f"{obje}_{hue}"
            cond_dict[key] = [cs_dict[f"{obje}_{hue}_{s}"] for s in SUB_LIST]
    cond_df = pd.DataFrame(cond_dict)

    corr = pd.DataFrame(index=cond_df.columns, columns=cond_df.columns, dtype=float)
    for c1 in cond_df.columns:
        for c2 in cond_df.columns:
            corr.loc[c1, c2] = cond_df[c1].corr(cond_df[c2], "spearman")
    return corr


def main():
    parser = argparse.ArgumentParser(description="Fig11: Correlation within object")
    parser.add_argument("--no-fisher", action="store_true",
                        help="Disable Fisher's z-transform for averaging correlations")
    args = parser.parse_args()
    use_fisher = not args.no_fisher

    ensure_output_dirs()

    print("Loading ΔC* CSP data ...")
    cs_dict, _, _ = build_csp_dc_dict()

    corr_matrix = compute_correlation_matrix(cs_dict)

    col_by_obje = []
    for obje in OBJE_LIST:
        for hue in HUE_LIST:
            col_by_obje.append(f"{obje}_{hue}")
    corr_obje = corr_matrix.reindex(index=col_by_obje, columns=col_by_obje)

    fisher_label = "Fisher z-transform" if use_fisher else "arithmetic mean"
    print(f"Figure 11: Correlation within object (averaging: {fisher_label})")

    print("  Individual object heatmaps ...")
    mask = np.triu(np.ones((6, 6), dtype=bool), k=1)

    HUE_LABELS = [0, 72, 119, 180, 253, 299]

    summary_lines = []
    summary_lines.append(f"Correlation Within Object — Summary (CSP in ΔC* units)")
    summary_lines.append(f"Averaging method: {fisher_label}")
    summary_lines.append(f"N subjects: {len(SUB_LIST)}")
    summary_lines.append("")

    for i, obje in enumerate(OBJE_LIST):
        block = np.array(corr_obje.iloc[i * 6:(i + 1) * 6, i * 6:(i + 1) * 6])
        mean_corr = mean_corr_from_matrix(block, use_fisher=use_fisher)
        print(f"  {obje} mean r = {mean_corr:.4f}")
        summary_lines.append(f"{obje:>8s}: mean r = {mean_corr:.4f}")

        fig = plt.figure(figsize=(4.4, 4))
        sns.heatmap(
            pd.DataFrame(block, index=HUE_LABELS, columns=HUE_LABELS),
            mask=mask, annot=True, cmap="coolwarm",
            vmax=1, vmin=-1, cbar=False)
        plt.xticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], HUE_LABELS, rotation=0, fontsize=16)
        plt.yticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], HUE_LABELS, rotation=0, fontsize=16)
        plt.tight_layout()

        label = chr(ord("a") + i)
        savefig(fig, "IndividualDiff_WithinObject", f"heatmap_{label}_{obje}")
        plt.close(fig)

    print("  Average across real objects ...")
    real_blocks = [
        np.array(corr_obje.iloc[i * 6:(i + 1) * 6, i * 6:(i + 1) * 6])
        for i in range(4)
    ]
    hue_corr = mean_corr_matrices(real_blocks, use_fisher=use_fisher)

    mean_real = mean_corr_from_matrix(hue_corr, use_fisher=use_fisher)
    print(f"  Real-object mean r = {mean_real:.4f}")
    summary_lines.append("")
    summary_lines.append(f"Real-object average: mean r = {mean_real:.4f}")

    fig = plt.figure(figsize=(4, 4))
    sns.heatmap(pd.DataFrame(hue_corr, index=HUE_LABELS, columns=HUE_LABELS),
                mask=mask, annot=True, cmap="coolwarm", vmax=1, vmin=-1, cbar=False)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    savefig(fig, "IndividualDiff_WithinObject", "heatmap_realobj_average")
    plt.close(fig)

    print("  Scatter: correlation vs. hue difference ...")
    corr_real = hue_corr
    corr_control = np.array(corr_obje.iloc[24:30, 24:30])

    xlim, ylim = (-10, 190), (-1, 1)
    res = 300
    bg_y = np.linspace(ylim[0], ylim[1], res)
    bg_values = np.tile(bg_y.reshape(-1, 1), (1, res))

    for data, name in [(corr_real, "realobje"), (corr_control, "control")]:
        hue_gap_list, corr_list = [], []
        for i in range(6):
            for j in range(6):
                gap = abs(abs(abs(HUE_LIST[i] - HUE_LIST[j]) - 180) - 180)
                hue_gap_list.append(gap)
                corr_list.append(data[i, j])

        fig = plt.figure(figsize=(4, 4))
        plt.scatter(hue_gap_list, corr_list, color="black", s=15)
        plt.xlim([-10, 190])
        plt.ylim([-1, 1.02])
        plt.xticks([0, 30, 60, 90, 120, 150, 180], fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(alpha=0.5)
        plt.xlabel("Hue difference", fontsize=18)
        plt.ylabel("Correlation coefficient", fontsize=18)
        plt.imshow(bg_values, extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
                   origin="lower", cmap="coolwarm", alpha=0.4, aspect="auto")
        pylab.box(False)
        plt.tight_layout()
        savefig(fig, "IndividualDiff_WithinObject", f"scatter_{name}")
        plt.close(fig)

    print("  Illustration: CSP distribution for Dress across hues ...")
    obje_illus = "dress"
    HUE_LABELS = [0, 72, 119, 180, 253, 299]

    all_dc_vals = [v for v in cs_dict.values() if not np.isnan(v)]
    xmin_illus = min(all_dc_vals) - 3
    xmax_illus = max(all_dc_vals) + 3

    n_hue = len(HUE_LIST)
    fig_illus = plt.figure(figsize=(10, 3))
    ax_illus = fig_illus.gca()
    ypos_illus = (n_hue - 1) - np.arange(n_hue)
    jitter = 0.10
    means, sds = [], []
    for y, hue in zip(ypos_illus, HUE_LIST):
        v = np.array([cs_dict[f"{obje_illus}_{hue}_{sub}"] for sub in SUB_LIST])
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
    plt.ylabel("Hue", fontsize=25)
    plt.xlim([xmin_illus, xmax_illus])
    plt.yticks(
        (n_hue - 1) - np.arange(n_hue),
        [f"{h}°" for h in HUE_LABELS], fontsize=25)
    plt.tick_params(labelsize=15)
    pylab.box(False)
    plt.grid(alpha=0.3, zorder=1)
    plt.tight_layout()
    savefig(fig_illus, "IndividualDiff_WithinObject", "csp_distribution_dress")
    plt.close(fig_illus)

    print("  Bootstrap CI (2000 resamples) ...")
    np.random.seed(RANDOM_SEED)
    n = N_BOOTSTRAP_CORR
    corr_control_list, corr_realobje_list = [], []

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

        boot_obje = boot_corr.reindex(index=col_by_obje, columns=col_by_obje)

        boot_real_blocks = [
            np.array(boot_obje.iloc[i * 6:(i + 1) * 6, i * 6:(i + 1) * 6])
            for i in range(4)
        ]
        hc = mean_corr_matrices(boot_real_blocks, use_fisher=use_fisher)
        corr_realobje_list.append(mean_corr_from_matrix(hc, use_fisher=use_fisher))

        ctrl_block = np.array(boot_obje.iloc[24:30, 24:30])
        corr_control_list.append(mean_corr_from_matrix(ctrl_block, use_fisher=use_fisher))

    summary_lines.append("")
    summary_lines.append(f"Bootstrap ({n} resamples):")
    for label, data in [("Real object", corr_realobje_list), ("Control", corr_control_list)]:
        m = np.mean(data)
        lo = np.percentile(data, 2.5)
        hi = np.percentile(data, 97.5)
        print(f"  {label}: mean={m:.4f}, CI=[{lo:.4f}, {hi:.4f}]")
        summary_lines.append(f"  {label}: mean r = {m:.4f}, 95% CI = [{lo:.4f}, {hi:.4f}]")

    summary_path = output_path("IndividualDiff_WithinObject", "correlation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    print(f"  Summary saved: IndividualDiff_WithinObject/correlation_summary.txt")

    print("Done.")


if __name__ == "__main__":
    main()
