#!/usr/bin/env python3
"""The mixed model of mixedmodel_ising_temperature_edi.py (same PREDICTOR, EDI_ONE), applied to CrEn
and the MEM metrics.

  - CrEn (unfiltered): within-network mean over the network's ROI pairs, and whole brain =
    mean over all cortical ROI pairs (upper triangle).
  - MEM metrics (n_distinct_states, transition_rate, energy_trace_mean): per network from
    the 500 random 10-ROI subsets, averaged over draws, plus the between-network model
    (7 vertex-weighted network signals). The between-network model is not a whole-brain
    version of the network models (different input and state space), so it is reported
    separately (raw p) and does not gate the network tests.

Outcome per subject and task = ses-02 minus ses-01, final paired subjects. Model (ML):
    delta ~ EDI_ONE_z * C(task, Sum) + (1 | subject)
p_step_down: networks = BH-FDR across the 7 networks. CrEn: whole brain is the first-step
gate (raw p). MEM: no gate; between-network raw p.
"""
import json
import os

import numpy as np
import pandas as pd

from mixedmodel_ising_temperature_edi import PAIRED_JSON, TASKS, NETWORKS, OUT_DIR, PREDICTOR, load_predictors, add_z, run_mixed, add_step_down
from correlate_cross_sampen_mem_schaefer300 import (
    RAW_DIR, MEM_METRICS, network_masks, within_network_mean, load_mem_network_values,
)
from correlate_cross_sampen_mem_between_network import load_mem_between_network
from compute_cross_sampen_network_stats import subjects_for_task


def cren_deltas(masks):
    """subject, task, comparison, delta for CrEn (whole-brain + 7 networks)."""
    rows = []
    for task in TASKS:
        for subject in subjects_for_task(task):
            d = np.load(os.path.join(RAW_DIR, f"{subject}_task-{task}_cross_sampen.npz"), allow_pickle=True)
            mat1, mat2 = d["ses01"], d["ses02"]
            iu = np.triu_indices(mat1.shape[0], k=1)
            rows.append(dict(subject=subject, task=task, comparison="whole-brain",
                             delta=np.nanmean(mat2[iu]) - np.nanmean(mat1[iu])))
            for net in NETWORKS:
                rows.append(dict(subject=subject, task=task, comparison=net,
                                 delta=within_network_mean(mat2, masks[net]) - within_network_mean(mat1, masks[net])))
    return pd.DataFrame(rows)


def mem_deltas(metric, paired):
    """subject, task, comparison, delta for one MEM metric (between-network model + 7 networks)."""
    rows = []
    for task in TASKS:
        sources = {"between-network": load_mem_between_network(task)}
        for net in NETWORKS:
            sources[net] = load_mem_network_values(task, net)
        for label, wide in sources.items():
            wide = wide.loc[wide.index.isin(paired[task])]
            delta = (wide[(metric, "ses-02")] - wide[(metric, "ses-01")]).dropna()
            rows += [dict(subject=s, task=task, comparison=label, delta=v) for s, v in delta.items()]
    return pd.DataFrame(rows)


def main():
    paired = json.load(open(PAIRED_JSON))
    edi = load_predictors()[["subject", PREDICTOR]]
    measures = {"CrEn": cren_deltas(network_masks())}
    for metric in MEM_METRICS:
        measures[f"MEM_{metric}"] = mem_deltas(metric, paired)

    all_res = []
    for name, deltas in measures.items():
        rows = []
        for label in deltas["comparison"].unique():
            long = deltas[deltas["comparison"] == label].merge(edi, on="subject").dropna()
            rows.append(dict(measure=name, comparison=label,
                             **run_mixed(add_z(long, [PREDICTOR]), PREDICTOR, y="delta")))
        all_res.append(add_step_down(pd.DataFrame(rows), "p_avg"))
    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(f"{OUT_DIR}/mixedmodel_{PREDICTOR}_CrEn_MEM.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["measure", "comparison", "n_subjects", "n_obs", "beta_avg", "se_avg", "p_avg", "p_step_down",
            "p_interaction", "beta_rest", "beta_meditation", "beta_music", "beta_movie", "convergence_warning"]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
