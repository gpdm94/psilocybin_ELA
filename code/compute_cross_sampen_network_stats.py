#!/usr/bin/env python3
"""Within- and between-network cross-sample entropy (CrEn), psilocybin (ses-02) vs
baseline (ses-01), paired Wilcoxon signed-rank test (Figure 5A; Figure S16 with
--cross-sampen-dir on the band-pass variants).

Reads the per-subject 300x300 CrEn matrices written by
compute_cross_sampen_tedana_surface.py (raw/). For every task, each of the 7 Yeo-network
within-network blocks and 21 between-network blocks is averaged per subject and session
(diagonal excluded for within-network blocks), and the sessions are compared with a paired
Wilcoxon test. BH-FDR across the 28 blocks, separately per task.
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import argparse
import json
import os
import sys
from itertools import combinations_with_replacement

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import phase_connectome as pc
import tedana_surface as ts
from plot_style import (
    PUB_RC, NETWORK_GRID_ORDER, NETWORK_DISPLAY, sig_stars,
)

CROSS_SAMPEN_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/cross_sampen"
RAW_DIR = os.path.join(CROSS_SAMPEN_DIR, "raw")
FINAL_PAIRED_SUBJECTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "final_paired_subjects.json")
with open(FINAL_PAIRED_SUBJECTS_PATH) as _f:
    FINAL_PAIRED_SUBJECTS = json.load(_f)
ATLAS = "4S356Parcels"
TASKS = ["rest", "meditation", "music", "movie"]
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def network_masks():
    roi_names, _, _ = ts.cortical_roi_order(ATLAS)
    networks = pc.network_labels_schaefer(np.array(roi_names), atlas=ATLAS, combine_hemispheres=True)
    return {net: (networks == net) for net in NETWORK_ORDER}, list(roi_names)


def block_mean(mat, mask_a, mask_b, within):
    block = mat[np.ix_(mask_a, mask_b)]
    if within:
        iu = np.triu_indices(block.shape[0], k=1)
        return np.nanmean(block[iu])
    return np.nanmean(block)


def subjects_for_task(task):
    """Subjects with a cached raw matrix AND present in the authoritative
    final_paired_subjects.json for this task -- raw/ alone is not enough,
    since it still holds matrices computed before the subject list was
    updated (no entropy recomputation means stale/excluded scans are never
    deleted from raw/, just no longer supposed to be used)."""
    prefix_suffix = f"_task-{task}_cross_sampen.npz"
    on_disk = {f[: -len(prefix_suffix)] for f in os.listdir(RAW_DIR) if f.endswith(prefix_suffix)}
    allowed = set(FINAL_PAIRED_SUBJECTS[task])
    return sorted(on_disk & allowed)


def main():
    masks, roi_names = network_masks()
    pairs = list(combinations_with_replacement(NETWORK_ORDER, 2))  # 28: 7 within + 21 between

    rows = []
    per_task_subject_vals = {}  # task -> {(netA,netB): (ses1_vals, ses2_vals, subjects)}

    for task in TASKS:
        subjects = subjects_for_task(task)
        print(f"task-{task}: {len(subjects)} subjects", flush=True)
        block_vals = {p: ([], []) for p in pairs}
        for subject in subjects:
            d = np.load(os.path.join(RAW_DIR, f"{subject}_task-{task}_cross_sampen.npz"),
                        allow_pickle=True)
            mat1, mat2 = d["ses01"], d["ses02"]
            for (na, nb) in pairs:
                within = (na == nb)
                v1 = block_mean(mat1, masks[na], masks[nb], within)
                v2 = block_mean(mat2, masks[na], masks[nb], within)
                block_vals[(na, nb)][0].append(v1)
                block_vals[(na, nb)][1].append(v2)
        per_task_subject_vals[task] = {p: (np.array(v1), np.array(v2), subjects)
                                        for p, (v1, v2) in block_vals.items()}

        for (na, nb), (v1, v2, _) in per_task_subject_vals[task].items():
            diff = v2 - v1
            stat, pval = wilcoxon(v2, v1)
            dz = diff.mean() / diff.std(ddof=1)
            rows.append({
                "task": task, "network_A": na, "network_B": nb,
                "relation": "within" if na == nb else "between",
                "n_subjects": len(v1),
                "mean_ses01": v1.mean(), "mean_ses02": v2.mean(),
                "mean_diff": diff.mean(), "median_diff": np.median(diff),
                "cohens_dz": dz, "wilcoxon_stat": stat, "wilcoxon_p": pval,
            })

    df = pd.DataFrame(rows)
    # BH-FDR per task, never pooled across tasks (same convention as the MEM analyses).
    df["fdr_p"] = df.groupby("task")["wilcoxon_p"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    df["significant"] = df["fdr_p"] < 0.05
    df = df.sort_values(["task", "relation", "cohens_dz"], ascending=[True, True, False])

    csv_path = os.path.join(CROSS_SAMPEN_DIR, "network_level_paired_wilcoxon.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nsaved -> {csv_path}", flush=True)

    print(f"\n{df['significant'].sum()}/{len(df)} rows FDR-significant (q<0.05)\n", flush=True)
    sig = df[df["significant"]].sort_values("cohens_dz", key=np.abs, ascending=False)
    with pd.option_context("display.width", 140, "display.max_rows", None):
        print(sig[["task", "network_A", "network_B", "relation", "mean_diff", "cohens_dz", "fdr_p"]]
              .to_string(index=False), flush=True)

    n = len(NETWORK_GRID_ORDER)
    labels = [NETWORK_DISPLAY[net] for net in NETWORK_GRID_ORDER]
    task_grids = {}
    for task in TASKS:
        dz_grid = np.full((n, n), np.nan)
        star_grid = np.full((n, n), "", dtype=object)
        sub = df[df["task"] == task]
        for _, r in sub.iterrows():
            i = NETWORK_GRID_ORDER.index(r["network_A"])
            j = NETWORK_GRID_ORDER.index(r["network_B"])
            dz_grid[i, j] = dz_grid[j, i] = r["cohens_dz"]
            stars = sig_stars(r["fdr_p"])
            star_grid[i, j] = star_grid[j, i] = "" if stars == "ns" else stars
        task_grids[task] = (dz_grid, star_grid)

    vmax = max(np.nanmax(np.abs(g)) for g, _ in task_grids.values())
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(2, 2, figsize=(9, 9))
        for ax, task in zip(axes.ravel(), TASKS):
            dz_grid, star_grid = task_grids[task]
            im = ax.imshow(dz_grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            for i in range(n):
                for j in range(n):
                    if np.isnan(dz_grid[i, j]):
                        continue
                    if star_grid[i, j]:
                        ax.text(j, i - 0.18, star_grid[i, j],
                                ha="center", va="center", fontsize=8, fontweight="bold")
                    ax.text(j, i + 0.1, f"{dz_grid[i, j]:.2f}",
                            ha="center", va="center", fontsize=6)
            ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticks(range(n)); ax.set_yticklabels(labels)
            ax.tick_params(length=0)
            ax.set_title(task.capitalize(), fontweight="bold")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label("Cohen's dz (Psilocybin − Baseline)")
        out_path = os.path.join(CROSS_SAMPEN_DIR, "fig_crben_wilcoxon_network_grid_all_tasks.png")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    # --cross-sampen-dir lets this same Wilcoxon test run against any filtered
    # variant's output (e.g. compute_cross_sampen_tedana_surface.py --filt-lo/--filt-hi)
    # without duplicating this script -- only the module-level globals change,
    # so importing subjects_for_task()/network_masks() etc. elsewhere is unaffected.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cross-sampen-dir", default=CROSS_SAMPEN_DIR,
                     help="Root folder with raw/ cross-SampEn matrices (default: unfiltered results).")
    args = ap.parse_args()
    CROSS_SAMPEN_DIR = args.cross_sampen_dir
    RAW_DIR = os.path.join(CROSS_SAMPEN_DIR, "raw")
    main()
