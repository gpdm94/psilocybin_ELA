"""Psilocybin effect on personalized Ising temperature: paired tests, FDR and
Figures 1 and S1.

Input: per-subject temperatures estimated with the code of Ruffini et al. (2022)
(see ../mem_ising/README.md), one CSV per task and node set, with columns
subject, session (ses-01 / ses-02) and temperature:
  <task>_schaefer300_full/personalized_ising_temperature_ruffini_code.csv        whole brain
  <task>_schaefer300_wholenetwork/<network>/personalized_ising_temperature_ruffini_code.csv

Statistics (subjects with both sessions): Wilcoxon signed-rank and paired t-test
(psilocybin vs baseline), and the group percentage change 100 * mean(delta) /
mean(baseline). Benjamini-Hochberg FDR in two families:
  - networks: per task, across the 7 networks (never pooled across tasks);
  - whole brain: across the 4 tasks. Figure S1 shows the uncorrected whole-brain
    p-value (one test per task); the q-value is saved for reference.

Outputs, in <MEM output>/:
  ising_temperature_group_stats.csv
  ising_temperature_ruffini_style_figures/fig_network_all_tasks_grid.png    (Figure 1)
  ising_temperature_ruffini_style_figures/fig_wholebrain_all_tasks_grid.png (Figure S1)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from common import (RESULTS_ROOT, TASKS, NETWORK_GRID_ORDER, NETWORK_DISPLAY, COND_LABELS,
                    COND_COLORS, PUB_RC, bh_fdr, sig_stars)

NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
WHOLEBRAIN_CSV_TMPL = (RESULTS_ROOT + "/{task}_schaefer300_full/"
                       "personalized_ising_temperature_ruffini_code.csv")
NETWORK_CSV_TMPL = (RESULTS_ROOT + "/{task}_schaefer300_wholenetwork/{net}/"
                    "personalized_ising_temperature_ruffini_code.csv")
OUT_CSV = os.path.join(RESULTS_ROOT, "ising_temperature_group_stats.csv")
OUT_DIR = os.path.join(RESULTS_ROOT, "ising_temperature_ruffini_style_figures")


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def load_wide(csv_path):
    df = pd.read_csv(csv_path)
    return df.pivot(index="subject", columns="session", values="temperature").dropna()


def paired_stats(wide, label):
    delta = wide["ses-02"] - wide["ses-01"]
    _, p_w = wilcoxon(wide["ses-02"], wide["ses-01"])
    _, p_t = ttest_rel(wide["ses-02"], wide["ses-01"])
    pct = 100 * delta.mean() / wide["ses-01"].mean()
    return dict(label=label, n_paired_subjects=len(wide),
                mean_temperature_ses01=wide["ses-01"].mean(), mean_temperature_ses02=wide["ses-02"].mean(),
                pct_change=pct, wilcoxon_p=p_w, ttest_p=p_t)


def compute_stats():
    rows = []
    for task in TASKS:
        r = paired_stats(load_wide(WHOLEBRAIN_CSV_TMPL.format(task=task)), f"{task}/whole-brain")
        r.update(task=task, network=np.nan)
        rows.append(r)
        for net in NETWORKS:
            r = paired_stats(load_wide(NETWORK_CSV_TMPL.format(task=task, net=net)), f"{task}/{net}")
            r.update(task=task, network=net)
            rows.append(r)
    df = pd.DataFrame(rows)

    wb = df.network.isna()
    df.loc[wb, "wilcoxon_q"] = bh_fdr(df.loc[wb, "wilcoxon_p"].values)
    df.loc[wb, "ttest_q"] = bh_fdr(df.loc[wb, "ttest_p"].values)
    df.loc[wb, "fdr_family"] = "wholebrain (n=4, across tasks)"
    for task in TASKS:
        idx = (~wb) & (df.task == task)
        df.loc[idx, "wilcoxon_q"] = bh_fdr(df.loc[idx, "wilcoxon_p"].values)
        df.loc[idx, "ttest_q"] = bh_fdr(df.loc[idx, "ttest_p"].values)
        df.loc[idx, "fdr_family"] = f"network/{task} (n=7 networks)"
    return df[["task"] + [c for c in df.columns if c != "task"]]


def star_lookup(df):
    """p used for the figure stars: q for networks, uncorrected p for the whole brain."""
    out = {}
    for _, row in df.iterrows():
        net = row["network"] if pd.notna(row["network"]) else None
        out[(row["task"], net)] = row["wilcoxon_p"] if net is None else row["wilcoxon_q"]
    return out


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def draw_boxplot_panel(ax, wide, sig_p, show_ylabel=False, show_xticklabels=True, column_title=None,
                       xticklabel_rotation=0):
    ses01, ses02 = wide["ses-01"].values, wide["ses-02"].values
    stars = sig_stars(sig_p)
    bp = ax.boxplot([ses01, ses02], patch_artist=True, medianprops=dict(color="black"), widths=0.6)
    for patch, cond in zip(bp["boxes"], ["ses-01", "ses-02"]):
        patch.set_facecolor(COND_COLORS[cond])
    ax.set_xticks([1, 2])
    if show_xticklabels:
        labels = ax.set_xticklabels([COND_LABELS["ses-01"], COND_LABELS["ses-02"]])
        if xticklabel_rotation:
            for lab in labels:
                lab.set_rotation(xticklabel_rotation)
                lab.set_ha("right")
                lab.set_rotation_mode("anchor")
    else:
        ax.set_xticklabels(["", ""])
    ymax = max(ses01.max(), ses02.max())
    ymin = min(ses01.min(), ses02.min())
    yr = ymax - ymin
    bar_y = ymax + 0.09 * yr
    star_y = bar_y + 0.035 * yr
    ax.plot([1, 1, 2, 2], [bar_y, bar_y + 0.02 * yr, bar_y + 0.02 * yr, bar_y],
            color="black", lw=0.8, clip_on=False)
    ax.text(1.5, star_y, stars, ha="center", va="bottom", fontsize=9, clip_on=False)
    ax.set_ylim(ymin - 0.06 * yr, star_y + 0.14 * yr)
    if show_ylabel:
        ax.set_ylabel("Ising temperature")
    if column_title:
        ax.set_title(column_title, fontsize=10, fontweight="bold")


def draw_delta_panel(ax, wide, show_ylabel=False, show_xlabel=True):
    """Per-subject change; the label gives the group change 100 * mean(delta) / mean(baseline)."""
    ses01, ses02 = wide["ses-01"].values, wide["ses-02"].values
    delta = ses02 - ses01
    pct = 100 * delta.mean() / ses01.mean()
    ax.bar(np.arange(1, len(delta) + 1), delta, color="#4c72b0", width=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(delta.mean(), color="gray", lw=0.8, ls="--")
    if show_xlabel:
        ax.set_xlabel("Subjects")
    if show_ylabel:
        ax.set_ylabel("Delta")
    dmax, dmin = delta.max(), delta.min()
    drange = dmax - dmin
    ax.set_ylim(dmin - 0.08 * drange, dmax + 0.28 * drange)
    ax.text(0.97, dmax + 0.13 * drange, f"Δ={pct:+.1f}%",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5)


def plot_wholebrain_grid(stars_p):
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(2, len(TASKS), figsize=(3.4 * len(TASKS), 6.0))
        for col, task in enumerate(TASKS):
            wide = load_wide(WHOLEBRAIN_CSV_TMPL.format(task=task))
            draw_boxplot_panel(axes[0, col], wide, stars_p[(task, None)], show_ylabel=(col == 0),
                               column_title=task.capitalize())
            draw_delta_panel(axes[1, col], wide, show_ylabel=(col == 0))
        fig.suptitle("Ising temperature for Baseline and Psilocybin", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = f"{OUT_DIR}/fig_wholebrain_all_tasks_grid.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"saved {out_path}")


def plot_network_grid(stars_p):
    with plt.rc_context(PUB_RC):
        n_rows, n_tasks = len(NETWORK_GRID_ORDER), len(TASKS)
        fig, axes = plt.subplots(n_rows, 2 * n_tasks, figsize=(3.4 * n_tasks, 2.1 * n_rows))
        for row, net in enumerate(NETWORK_GRID_ORDER):
            is_last_row = row == n_rows - 1
            for col, task in enumerate(TASKS):
                wide = load_wide(NETWORK_CSV_TMPL.format(task=task, net=net))
                draw_boxplot_panel(axes[row, 2 * col], wide, stars_p[(task, net)], show_ylabel=(col == 0),
                                   show_xticklabels=is_last_row, xticklabel_rotation=30)
                draw_delta_panel(axes[row, 2 * col + 1], wide, show_ylabel=(col == 0), show_xlabel=is_last_row)
        fig.suptitle("Ising temperature for Baseline and Psilocybin", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=[0.09, 0, 1, 0.92])
        # task names centred over each box+delta pair, network names left of each row
        fig.canvas.draw()
        for col, task in enumerate(TASKS):
            pos_box = axes[0, 2 * col].get_position()
            pos_delta = axes[0, 2 * col + 1].get_position()
            fig.text((pos_box.x0 + pos_delta.x1) / 2, max(pos_box.y1, pos_delta.y1) + 0.012,
                     task.capitalize(), ha="center", va="bottom", fontsize=11, fontweight="bold")
        for row, net in enumerate(NETWORK_GRID_ORDER):
            pos_box = axes[row, 0].get_position()
            fig.text(pos_box.x0 - 0.045, (pos_box.y0 + pos_box.y1) / 2, NETWORK_DISPLAY.get(net, net),
                     ha="right", va="center", fontsize=11, fontweight="bold")
        out_path = f"{OUT_DIR}/fig_network_all_tasks_grid.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = compute_stats()
    df.to_csv(OUT_CSV, index=False)
    print(f"saved {OUT_CSV}")
    stars_p = star_lookup(df)
    plot_wholebrain_grid(stars_p)
    plot_network_grid(stars_p)


if __name__ == "__main__":
    main()
