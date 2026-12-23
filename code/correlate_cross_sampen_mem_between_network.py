#!/usr/bin/env python3
"""Between-network CrEn change vs the change in the between-network MEM metrics, per
subject and task (Figure S19).

The between-network MEM is one 7-node model (one node per Yeo network), so its metrics are
whole-system values. CrEn is collapsed to match: the mean of the 21 between-network block
averages, each network counted once (not weighted by its number of ROI pairs). Also saves
the per-subject CrEn of all 28 network blocks (all_network_pairs_per_subject_values.csv).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from compute_cross_sampen_network_stats import (
    CROSS_SAMPEN_DIR, RAW_DIR, NETWORK_ORDER, network_masks, block_mean, subjects_for_task,
)
from correlate_cross_sampen_mem_schaefer300 import MEM_METRIC_LABELS
from plot_style import PUB_RC, sig_stars

ENERGY_LANDSCAPE_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/energy_landscape/elapy_output"
TASKS = ["rest", "meditation", "music", "movie"]
MEM_METRICS = list(MEM_METRIC_LABELS.keys())
BETWEEN_PAIRS = list(combinations(NETWORK_ORDER, 2))  # 21


def load_all_pairs_per_subject(task, masks):
    subjects = subjects_for_task(task)
    rows = []
    for subject in subjects:
        d = np.load(os.path.join(RAW_DIR, f"{subject}_task-{task}_cross_sampen.npz"),
                    allow_pickle=True)
        mat1, mat2 = d["ses01"], d["ses02"]
        for na, nb in [(n, n) for n in NETWORK_ORDER] + BETWEEN_PAIRS:
            within = (na == nb)
            v1 = block_mean(mat1, masks[na], masks[nb], within)
            v2 = block_mean(mat2, masks[na], masks[nb], within)
            rows.append({"subject": subject, "network_A": na, "network_B": nb,
                         "relation": "within" if within else "between",
                         "ses01": v1, "ses02": v2})
    return pd.DataFrame(rows)


def load_mem_between_network(task):
    path = os.path.join(ENERGY_LANDSCAPE_DIR, f"{task}_schaefer300", "between_network", "dynamics.csv")
    df = pd.read_csv(path)
    wide = df.pivot(index="subject", columns="session", values=MEM_METRICS)
    return wide


def main():
    masks, _ = network_masks()
    all_pairs = []
    rows = []

    for task in TASKS:
        print(f"\n=== task-{task} ===", flush=True)
        pairs_df = load_all_pairs_per_subject(task, masks)
        pairs_df.insert(0, "task", task)
        all_pairs.append(pairs_df)
        print(f"  all 28 network-pair values loaded: {pairs_df['subject'].nunique()} subjects", flush=True)

        between = pairs_df[pairs_df.relation == "between"]
        whole_between = (between.groupby("subject")[["ses01", "ses02"]]
                          .mean())  # mean of the 21 pair-level means, per subject
        diff_cs = whole_between["ses02"] - whole_between["ses01"]

        mem = load_mem_between_network(task)
        for metric in MEM_METRICS:
            mem_diff = mem[(metric, "ses-02")] - mem[(metric, "ses-01")]
            merged = pd.concat([diff_cs.rename("cross_sampen_diff"),
                                 mem_diff.rename("mem_diff")], axis=1).dropna()
            if len(merged) < 6:
                continue
            r, p = stats.spearmanr(merged["cross_sampen_diff"], merged["mem_diff"])
            rows.append({"task": task, "mem_metric": metric, "n": len(merged),
                         "spearman_r": r, "p_raw": p})

    all_pairs_df = pd.concat(all_pairs, ignore_index=True)
    pairs_out = os.path.join(CROSS_SAMPEN_DIR, "all_network_pairs_per_subject_values.csv")
    all_pairs_df.to_csv(pairs_out, index=False)
    print(f"\nsaved full 28-pair per-subject cross-SampEn table -> {pairs_out}", flush=True)

    df = pd.DataFrame(rows)
    # Per-task correction, not pooled across tasks -- see compute_cross_sampen_network_stats.py
    df["p_fdr"] = df.groupby("task")["p_raw"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    df["significant"] = df["p_fdr"] < 0.05
    df = df.sort_values("spearman_r", key=np.abs, ascending=False)

    csv_path = os.path.join(CROSS_SAMPEN_DIR, "cross_sampen_vs_mem_between_network_correlations.csv")
    df.to_csv(csv_path, index=False)
    print(f"saved -> {csv_path}\n", flush=True)
    with pd.option_context("display.width", 140):
        print(df.to_string(index=False), flush=True)

    n_task, n_met = len(TASKS), len(MEM_METRICS)
    r_grid = np.full((n_task, n_met), np.nan)
    star_grid = np.full((n_task, n_met), "", dtype=object)
    for _, row in df.iterrows():
        i, j = TASKS.index(row["task"]), MEM_METRICS.index(row["mem_metric"])
        r_grid[i, j] = row["spearman_r"]
        stars = sig_stars(row["p_fdr"])
        star_grid[i, j] = "" if stars == "ns" else stars

    task_labels = [t.capitalize() for t in TASKS]
    met_labels = [MEM_METRIC_LABELS[m] for m in MEM_METRICS]
    vmax = np.nanmax(np.abs(r_grid)) if np.any(~np.isnan(r_grid)) else 1.0
    with plt.rc_context(PUB_RC):
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        im = ax.imshow(r_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(n_task):
            for j in range(n_met):
                if np.isnan(r_grid[i, j]):
                    continue
                if star_grid[i, j]:
                    ax.text(j, i - 0.18, star_grid[i, j],
                            ha="center", va="center", fontsize=8, fontweight="bold")
                ax.text(j, i + 0.1, f"{r_grid[i, j]:.2f}",
                        ha="center", va="center", fontsize=7)
        ax.set_xticks(range(n_met)); ax.set_xticklabels(met_labels, rotation=30, ha="right")
        ax.set_yticks(range(n_task)); ax.set_yticklabels(task_labels)
        ax.tick_params(length=0)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("Spearman r (ΔCrEn vs ΔMEM metric)")
        ax.set_title("CrEn vs MEM, between-network", fontweight="bold")
        fig.tight_layout()
        fig_path = os.path.join(CROSS_SAMPEN_DIR, "fig_crben_mem_correlation_between.png")
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)
    print(f"saved -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
