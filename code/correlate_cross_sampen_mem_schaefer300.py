#!/usr/bin/env python3
"""Within-network CrEn change vs the change in the MEM metrics of the same network, per
subject and task (Figure 5C, Figure S18).

Change = ses-02 minus ses-01 per subject, so the sample size is the number of subjects
(55-59 per task). MEM metrics come from the 500 random 10-ROI subsets of each network
(../mem_ising/run_mem_within_network_random_subsets.py), averaged over the draws per subject
and session, as the closest MEM counterpart of CrEn averaged over all of a network's ROI
pairs. The per-subject within-network CrEn values are computed from raw/ and saved
(within_network_per_subject_values.csv).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import phase_connectome as pc
import tedana_surface as ts
from compute_cross_sampen_network_stats import subjects_for_task
from plot_style import (
    PUB_RC, NETWORK_GRID_ORDER, NETWORK_DISPLAY, sig_stars, COND_COLORS,
)

CROSS_SAMPEN_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/cross_sampen"
RAW_DIR = os.path.join(CROSS_SAMPEN_DIR, "raw")
ENERGY_LANDSCAPE_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/energy_landscape/elapy_output"
ATLAS = "4S356Parcels"
TASKS = ["rest", "meditation", "music", "movie"]
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
# Canonical metric display names -- matches plot_permutation_forest_grid.py's
# own NOCI_METRIC_DISPLAY (the project's other MEM-metric figure), not an
# independently invented wording.
MEM_METRIC_LABELS = {"n_distinct_states": "Distinct states",
                      "transition_rate": "Transition rate",
                      "energy_trace_mean": "Energy mean"}
MEM_METRICS = list(MEM_METRIC_LABELS.keys())
# Scatter marker color for CrEn-vs-MEM figures -- deliberately the opposite
# COND_COLORS pole (ses-01 green) from the CrEn-vs-Ising-temperature scatters
# (ses-02 purple), so the two correlation families are visually distinct.
MEM_MARKER_COLOR = COND_COLORS["ses-01"]


def network_masks():
    roi_names, _, _ = ts.cortical_roi_order(ATLAS)
    networks = pc.network_labels_schaefer(np.array(roi_names), atlas=ATLAS, combine_hemispheres=True)
    return {net: (networks == net) for net in NETWORK_ORDER}


def within_network_mean(mat, mask):
    block = mat[np.ix_(mask, mask)]
    iu = np.triu_indices(block.shape[0], k=1)
    return np.nanmean(block[iu])


def load_cross_sampen_within(task, masks):
    """Returns DataFrame: subject, network, ses01, ses02 (within-network cross-SampEn)."""
    subjects = subjects_for_task(task)
    rows = []
    for subject in subjects:
        d = np.load(os.path.join(RAW_DIR, f"{subject}_task-{task}_cross_sampen.npz"),
                    allow_pickle=True)
        mat1, mat2 = d["ses01"], d["ses02"]
        for net, mask in masks.items():
            rows.append({"subject": subject, "network": net,
                         "ses01": within_network_mean(mat1, mask),
                         "ses02": within_network_mean(mat2, mask)})
    return pd.DataFrame(rows)


def load_mem_network_values(task, network):
    """Returns DataFrame indexed by subject with columns (metric, session) wide,
    averaged over the 500 random-subset draws."""
    path = os.path.join(ENERGY_LANDSCAPE_DIR, f"{task}_schaefer300", "permutations",
                         f"{network}_per_subject_values.csv")
    df = pd.read_csv(path)
    avg = df.groupby(["subject", "session"])[MEM_METRICS].mean().reset_index()
    wide = avg.pivot(index="subject", columns="session", values=MEM_METRICS)
    return wide


def plot_combined_heatmap(df, out_path):
    """Single, non-redundant summary figure: all 4 tasks together (no
    Rest/others split -- that split only made sense for the main-figure
    exemplar, not for organizing supplementary content), one heatmap panel
    per task, a single shared color scale so panels are honestly comparable,
    and no companion scatter grid (the heatmap IS the full result; per-
    subject scatters are available as source data, not duplicated here)."""
    n_net, n_met = len(NETWORK_GRID_ORDER), len(MEM_METRICS)
    net_labels = [NETWORK_DISPLAY[net] for net in NETWORK_GRID_ORDER]
    met_labels = [MEM_METRIC_LABELS[m] for m in MEM_METRICS]

    task_grids = {}
    for task in TASKS:
        sub = df[df.task == task]
        r_grid = np.full((n_net, n_met), np.nan)
        star_grid = np.full((n_net, n_met), "", dtype=object)
        for _, row in sub.iterrows():
            i = NETWORK_GRID_ORDER.index(row["network"])
            j = MEM_METRICS.index(row["mem_metric"])
            r_grid[i, j] = row["spearman_r"]
            stars = sig_stars(row["p_fdr"])
            star_grid[i, j] = "" if stars == "ns" else stars
        task_grids[task] = (r_grid, star_grid)

    vmax = max(np.nanmax(np.abs(g)) for g, _ in task_grids.values())
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 9.4), gridspec_kw={"hspace": 0.5})
        for ax, task in zip(axes.ravel(), TASKS):
            r_grid, star_grid = task_grids[task]
            im = ax.imshow(r_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            for i in range(n_net):
                for j in range(n_met):
                    if np.isnan(r_grid[i, j]):
                        continue
                    if star_grid[i, j]:
                        ax.text(j, i - 0.18, star_grid[i, j],
                                ha="center", va="center", fontsize=8, fontweight="bold")
                    ax.text(j, i + 0.1, f"{r_grid[i, j]:.2f}",
                            ha="center", va="center", fontsize=6.5)
            ax.set_xticks(range(n_met)); ax.set_xticklabels(met_labels, rotation=30, ha="right")
            ax.set_yticks(range(n_net)); ax.set_yticklabels(net_labels)
            ax.tick_params(length=0)
            ax.set_title(task.capitalize(), fontweight="bold")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label("Spearman r (ΔCrEn vs ΔMEM metric)")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    print(f"saved -> {out_path}", flush=True)


def main():
    masks = network_masks()
    all_cross_sampen = []
    rows = []

    for task in TASKS:
        print(f"\n=== task-{task} ===", flush=True)
        cs_df = load_cross_sampen_within(task, masks)
        cs_df.insert(0, "task", task)
        all_cross_sampen.append(cs_df)
        print(f"  cross-SampEn within-network loaded: {cs_df['subject'].nunique()} subjects", flush=True)

        for network in NETWORK_ORDER:
            cs_net = cs_df[cs_df.network == network].set_index("subject")
            cs_diff = cs_net["ses02"] - cs_net["ses01"]

            mem = load_mem_network_values(task, network)

            for metric in MEM_METRICS:
                mem_ses01 = mem[(metric, "ses-01")]
                mem_ses02 = mem[(metric, "ses-02")]
                mem_diff = mem_ses02 - mem_ses01

                merged = pd.concat([cs_diff.rename("cross_sampen_diff"),
                                     mem_diff.rename("mem_diff")], axis=1).dropna()
                if len(merged) < 6:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=stats.ConstantInputWarning)
                    r, p = stats.spearmanr(merged["cross_sampen_diff"], merged["mem_diff"])
                rows.append({"task": task, "network": network, "mem_metric": metric,
                             "n": len(merged), "spearman_r": r, "p_raw": p})

    cross_sampen_long = pd.concat(all_cross_sampen, ignore_index=True)
    cs_out = os.path.join(CROSS_SAMPEN_DIR, "within_network_per_subject_values.csv")
    cross_sampen_long.to_csv(cs_out, index=False)
    print(f"\nsaved per-subject within-network cross-SampEn -> {cs_out}", flush=True)

    df = pd.DataFrame(rows)
    # Per-task correction, not pooled across tasks -- see compute_cross_sampen_network_stats.py
    df["p_fdr"] = df.groupby("task")["p_raw"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    df["significant"] = df["p_fdr"] < 0.05
    df = df.sort_values(["significant", "spearman_r"], key=lambda s: s if s.name != "spearman_r" else s.abs(),
                         ascending=[False, False])

    csv_path = os.path.join(CROSS_SAMPEN_DIR, "cross_sampen_vs_mem_within_network_correlations.csv")
    df.to_csv(csv_path, index=False)
    print(f"saved -> {csv_path}", flush=True)

    print(f"\n{df['significant'].sum()}/{len(df)} rows FDR-significant (q<0.05)\n", flush=True)
    sig = df[df.significant]
    if len(sig):
        with pd.option_context("display.width", 140, "display.max_rows", None):
            print(sig[["task", "network", "mem_metric", "n", "spearman_r", "p_fdr"]]
                  .to_string(index=False), flush=True)
    else:
        print("(none)", flush=True)

    heatmap_path = os.path.join(CROSS_SAMPEN_DIR, "fig_crben_mem_correlation_within.png")
    plot_combined_heatmap(df, heatmap_path)


if __name__ == "__main__":
    main()
