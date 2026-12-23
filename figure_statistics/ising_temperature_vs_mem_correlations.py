"""Correlation between the psilocybin-induced change in Ising temperature and the
change in the MEM metrics (Figures S12 and S2).

Per subject, the change is ses-02 minus ses-01. Spearman correlation, BH-FDR per task
(never pooled across tasks).
  - Within networks (Figure S12): network temperature vs the network's MEM metrics
    (average over the 500 random 10-ROI subsets); per task, 7 networks x 3 metrics = 21 tests.
  - Between networks (Figure S2): whole-brain temperature vs the between-network MEM
    model's metrics; per task, 3 tests.

Inputs (<MEM output>/):
  <task>_schaefer300_wholenetwork/<network>/personalized_ising_temperature_ruffini_code.csv
  <task>_schaefer300_full/personalized_ising_temperature_ruffini_code.csv
  <task>_schaefer300/permutations/<network>_per_subject_values.csv
  <task>_schaefer300/between_network/dynamics.csv

Outputs (<MEM output>/):
  ising_temperature_vs_mem_metrics_correlations_paired_main3.csv, fig_ising_temperature_mem_correlation.png
  ising_temperature_vs_mem_between_network_correlations.csv,      fig_ising_temperature_mem_correlation_between.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import (RESULTS_ROOT, TASKS, NETWORK_GRID_ORDER, NETWORK_DISPLAY, MEM_METRICS,
                    MEM_METRIC_LABELS, PUB_RC, bh_fdr, sig_stars)

NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
WITHIN_CSV = f"{RESULTS_ROOT}/ising_temperature_vs_mem_metrics_correlations_paired_main3.csv"
WITHIN_FIG = f"{RESULTS_ROOT}/fig_ising_temperature_mem_correlation.png"
BETWEEN_CSV = f"{RESULTS_ROOT}/ising_temperature_vs_mem_between_network_correlations.csv"
BETWEEN_FIG = f"{RESULTS_ROOT}/fig_ising_temperature_mem_correlation_between.png"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _temperature_delta(path):
    d = pd.read_csv(path)
    w = d.pivot(index="subject", columns="session", values="temperature").dropna()
    return (w["ses-02"] - w["ses-01"]).rename("dT")


def network_temperature_delta(task, network):
    return _temperature_delta(f"{RESULTS_ROOT}/{task}_schaefer300_wholenetwork/{network}/"
                              "personalized_ising_temperature_ruffini_code.csv")


def wholebrain_temperature_delta(task):
    return _temperature_delta(f"{RESULTS_ROOT}/{task}_schaefer300_full/"
                              "personalized_ising_temperature_ruffini_code.csv")


def network_mem_delta(task, network, metric):
    df = pd.read_csv(f"{RESULTS_ROOT}/{task}_schaefer300/permutations/{network}_per_subject_values.csv")
    avg = df.groupby(["subject", "session"])[metric].mean().reset_index()
    wide = avg.pivot(index="subject", columns="session", values=metric)
    return (wide["ses-02"] - wide["ses-01"]).rename("dM")


def between_mem_delta(task, metric):
    d = pd.read_csv(f"{RESULTS_ROOT}/{task}_schaefer300/between_network/dynamics.csv")
    w = d.pivot(index="subject", columns="session", values=metric).dropna()
    return (w["ses-02"] - w["ses-01"]).rename("dM")


def spearman(dT, dM):
    mg = pd.concat([dT, dM], axis=1).dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=stats.ConstantInputWarning)
        r, p = stats.spearmanr(mg.dT, mg.dM)
    return len(mg), r, p


def add_fdr(df):
    df["p_fdr"] = df.groupby("task")["p_raw"].transform(lambda p: bh_fdr(p.values))
    df["significant"] = df["p_fdr"] < 0.05
    return df


def compute_within():
    rows = []
    for task in TASKS:
        for network in NETWORKS:
            dT = network_temperature_delta(task, network)
            for metric in MEM_METRICS:
                n, r, p = spearman(dT, network_mem_delta(task, network, metric))
                rows.append(dict(task=task, network=network, mem_metric=metric, n=n, spearman_r=r, p_raw=p))
    return add_fdr(pd.DataFrame(rows))


def compute_between():
    rows = []
    for task in TASKS:
        dT = wholebrain_temperature_delta(task)
        for metric in MEM_METRICS:
            n, r, p = spearman(dT, between_mem_delta(task, metric))
            rows.append(dict(task=task, mem_metric=metric, n=n, spearman_r=r, p_raw=p))
    return add_fdr(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _annotate(ax, r_grid, star_grid, value_fontsize):
    for i in range(r_grid.shape[0]):
        for j in range(r_grid.shape[1]):
            if np.isnan(r_grid[i, j]):
                continue
            if star_grid[i, j]:
                ax.text(j, i - 0.18, star_grid[i, j], ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(j, i + 0.1, f"{r_grid[i, j]:.2f}", ha="center", va="center", fontsize=value_fontsize)


def plot_within(df):
    n_net, n_met = len(NETWORK_GRID_ORDER), len(MEM_METRICS)
    grids = {}
    for task in TASKS:
        r_grid = np.full((n_net, n_met), np.nan)
        star_grid = np.full((n_net, n_met), "", dtype=object)
        for _, row in df[df.task == task].iterrows():
            i, j = NETWORK_GRID_ORDER.index(row["network"]), MEM_METRICS.index(row["mem_metric"])
            r_grid[i, j] = row["spearman_r"]
            s = sig_stars(row["p_fdr"])
            star_grid[i, j] = "" if s == "ns" else s
        grids[task] = (r_grid, star_grid)
    vmax = max(np.nanmax(np.abs(g)) for g, _ in grids.values())
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 9.4), gridspec_kw={"hspace": 0.5})
        for ax, task in zip(axes.ravel(), TASKS):
            r_grid, star_grid = grids[task]
            im = ax.imshow(r_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            _annotate(ax, r_grid, star_grid, 6.5)
            ax.set_xticks(range(n_met))
            ax.set_xticklabels([MEM_METRIC_LABELS[m] for m in MEM_METRICS], rotation=30, ha="right")
            ax.set_yticks(range(n_net))
            ax.set_yticklabels([NETWORK_DISPLAY[n] for n in NETWORK_GRID_ORDER])
            ax.tick_params(length=0)
            ax.set_title(task.capitalize(), fontweight="bold")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label("Spearman r (ΔIsing temperature vs ΔMEM metric)")
        fig.savefig(WITHIN_FIG, bbox_inches="tight")
        plt.close(fig)
    print(f"saved {WITHIN_FIG}")


def plot_between(df):
    r_grid = np.full((len(TASKS), len(MEM_METRICS)), np.nan)
    star_grid = np.full(r_grid.shape, "", dtype=object)
    for _, row in df.iterrows():
        i, j = TASKS.index(row.task), MEM_METRICS.index(row.mem_metric)
        r_grid[i, j] = row.spearman_r
        s = sig_stars(row.p_fdr)
        star_grid[i, j] = "" if s == "ns" else s
    vmax = np.nanmax(np.abs(r_grid))
    with plt.rc_context(PUB_RC):
        fig, ax = plt.subplots(figsize=(4.4, 3.4))
        im = ax.imshow(r_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        _annotate(ax, r_grid, star_grid, 7)
        ax.set_xticks(range(len(MEM_METRICS)))
        ax.set_xticklabels([MEM_METRIC_LABELS[m] for m in MEM_METRICS], rotation=30, ha="right")
        ax.set_yticks(range(len(TASKS)))
        ax.set_yticklabels([t.capitalize() for t in TASKS])
        ax.tick_params(length=0)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("Spearman r\n(ΔIsing temperature vs ΔMEM metric)")
        ax.set_title("Ising temperature vs MEM, between-network", fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(BETWEEN_FIG, bbox_inches="tight")
        plt.close(fig)
    print(f"saved {BETWEEN_FIG}")


def main():
    within = compute_within()
    within.to_csv(WITHIN_CSV, index=False)
    plot_within(within)
    between = compute_between()
    between.to_csv(BETWEEN_CSV, index=False)
    plot_between(between)


if __name__ == "__main__":
    main()
