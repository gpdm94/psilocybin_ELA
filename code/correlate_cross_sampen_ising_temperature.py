#!/usr/bin/env python3
"""Within-network CrEn change vs the change in that network's personalized Ising
temperature, per subject and task (Figure 5B, Figure S17).

Change = ses-02 minus ses-01. Within-network only: the Ising temperature is a property of
one network's own model and has no between-network counterpart. CrEn values are read from
within_network_per_subject_values.csv (written by correlate_cross_sampen_mem_schaefer300.py).
Spearman correlation, BH-FDR across the 7 networks per task.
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

from plot_style import (
    NETWORK_CSV_TMPL, PUB_RC, NETWORK_GRID_ORDER, NETWORK_DISPLAY, sig_stars,
)

CROSS_SAMPEN_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/cross_sampen"
TASKS = ["rest", "meditation", "music", "movie"]
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def load_temperature(task, network):
    path = NETWORK_CSV_TMPL.format(task=task, net=network)
    df = pd.read_csv(path)
    wide = df.pivot(index="subject", columns="session", values="temperature")
    return wide


def main():
    cs = pd.read_csv(os.path.join(CROSS_SAMPEN_DIR, "within_network_per_subject_values.csv"))

    rows = []
    for task in TASKS:
        print(f"=== task-{task} ===", flush=True)
        for network in NETWORK_ORDER:
            cs_net = cs[(cs.task == task) & (cs.network == network)].set_index("subject")
            cs_diff = cs_net["ses02"] - cs_net["ses01"]

            temp = load_temperature(task, network)
            temp_diff = temp["ses-02"] - temp["ses-01"]

            merged = pd.concat([cs_diff.rename("cross_sampen_diff"),
                                 temp_diff.rename("temp_diff")], axis=1).dropna()
            if len(merged) < 6:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=stats.ConstantInputWarning)
                r, p = stats.spearmanr(merged["cross_sampen_diff"], merged["temp_diff"])
            rows.append({"task": task, "network": network, "n": len(merged),
                         "spearman_r": r, "p_raw": p})
            print(f"  {network}: n={len(merged)}, r={r:.3f}, p={p:.4g}", flush=True)

    df = pd.DataFrame(rows)
    # Per-task correction, not pooled across tasks -- same convention as the
    # MEM-metric correlations and this project's own temperature analyses.
    df["p_fdr"] = df.groupby("task")["p_raw"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    df["significant"] = df["p_fdr"] < 0.05
    df = df.sort_values("spearman_r", key=np.abs, ascending=False)

    csv_path = os.path.join(CROSS_SAMPEN_DIR, "cross_sampen_vs_ising_temperature_correlations.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nsaved -> {csv_path}", flush=True)
    print(f"{df['significant'].sum()}/{len(df)} FDR-significant\n", flush=True)
    with pd.option_context("display.width", 140):
        print(df.to_string(index=False), flush=True)

    n_net, n_task = len(NETWORK_GRID_ORDER), len(TASKS)
    r_grid = np.full((n_net, n_task), np.nan)
    star_grid = np.full((n_net, n_task), "", dtype=object)
    for _, row in df.iterrows():
        i, j = NETWORK_GRID_ORDER.index(row["network"]), TASKS.index(row["task"])
        r_grid[i, j] = row["spearman_r"]
        stars = sig_stars(row["p_fdr"])
        star_grid[i, j] = "" if stars == "ns" else stars

    net_labels = [NETWORK_DISPLAY[net] for net in NETWORK_GRID_ORDER]
    task_labels = [t.capitalize() for t in TASKS]
    vmax = np.nanmax(np.abs(r_grid)) if np.any(~np.isnan(r_grid)) else 1.0
    with plt.rc_context(PUB_RC):
        fig, ax = plt.subplots(figsize=(3.6, 4.6))
        im = ax.imshow(r_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(n_net):
            for j in range(n_task):
                if np.isnan(r_grid[i, j]):
                    continue
                if star_grid[i, j]:
                    ax.text(j, i - 0.18, star_grid[i, j],
                            ha="center", va="center", fontsize=8, fontweight="bold")
                ax.text(j, i + 0.1, f"{r_grid[i, j]:.2f}",
                        ha="center", va="center", fontsize=7)
        ax.set_xticks(range(n_task)); ax.set_xticklabels(task_labels, rotation=30, ha="right")
        ax.set_yticks(range(n_net)); ax.set_yticklabels(net_labels)
        ax.tick_params(length=0)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("Spearman r (ΔCrEn vs ΔIsing temperature)")
        ax.set_title("CrEn vs Ising temperature, within-network", fontweight="bold")
        fig.tight_layout()
        fig_path = os.path.join(CROSS_SAMPEN_DIR, "fig_crben_ising_temperature_correlation.png")
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)
    print(f"\nsaved -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
