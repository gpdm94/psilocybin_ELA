#!/usr/bin/env python3
"""Shared MEM functions: binarization, node selection, model fitting and metrics.

  - zscore_binarize(): per-scan z-score, +1 when z > 0, otherwise -1.
  - build_model_specs(): the between-network model (one node per network) and, per network,
    the 10 highest- and 10 lowest-switching ROIs.
  - build_pooled_matrix(): concatenates the binarized scans it is given (in the run
    scripts: all final paired subjects, both sessions) into one matrix for fitting. For the
    between-network model, each network's signal is the vertex-weighted average of its
    ROIs, z-scored and binarized per scan.
  - run_one_model(): fits the model (mem_elapy_modifications.fit_theis), computes the
    landscape and per-scan metrics (dynamics.csv) and the paired tests (paired_stats.csv,
    Wilcoxon with BH-FDR over the 3 reported metrics).
"""

from config import PROJECT_ROOT, ELAPY_PATH  # machine-specific paths (see config.py)
import argparse
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import elapy as ela
import mem_elapy_modifications as et

ATLAS = "Glasser"
TASKS = ["rest", "meditation", "music", "movie"]
SESSIONS = ["ses-01", "ses-02"]
N_SELECT = 10
MIN_FOR_SPLIT = 20
OUT_ROOT_TEMPLATE = (PROJECT_ROOT + "/results_phase_connectome/"
                      "tedana_surface/energy_landscape/elapy_output/{task}_glasser_cabnp")


def zscore_binarize(x):
    """x: (T, n) continuous. Returns (T, n) int8 in {-1, 1}."""
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (x - mu) / sd, 0.0)
    return np.where(z > 0, 1, -1).astype(np.int8)


def scan_cache_path(task):
    return os.path.join(
        PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
        "energy_landscape/_cache", f"{ATLAS}_{task}_scans.npz")




def build_model_specs(scans, net_of_roi, switch_agg="mean"):
    """Returns dict: model_name -> dict(kind='within'|'between', node_list=[...] or
    network_names=[...]). Node selection (top10/bottom10 vs single-set) follows the
    ROI-count rule from the plan.

    switch_agg controls how each ROI's per-scan microstate-switch statistic is
    pooled across the 125 scans into one ranking criterion:
      "mean" (original/default): per-scan RATE (switches per TR, i.e. scan-length
        normalized), averaged across scans -- a long scan and a short scan count
        equally toward the ranking.
      "sum": per-scan raw COUNT (not normalized), summed across scans -- total
        microstate switches across the whole pooled sample, so subjects/scans
        with more timepoints contribute more to the ranking (closer to Theis's
        own literal description, though their fixed-length-scan design made
        this equivalent to "mean" for them -- it isn't here, our scans vary
        367-723 TRs)."""
    roi_names0 = next(iter(scans.values()))[0]
    networks = sorted(set(net_of_roi.values()))
    roi_by_net = {net: [r for r in roi_names0 if net_of_roi.get(r) == net] for net in networks}

    specs = {"between_network": dict(kind="between", network_names=networks)}

    # pooled per-ROI switch statistic (binarize each scan's full continuous data
    # once, per-ROI, then rank within each network -- same Theis procedure
    # validated in the quick tests, now parameterized by switch_agg).
    switch_sum, switch_count = {}, {}
    for fn, (roi_names, x) in scans.items():
        b = zscore_binarize(x)  # (T, 360)
        switches = np.diff(b, axis=0) != 0
        per_scan = switches.sum(axis=0) if switch_agg == "sum" else switches.mean(axis=0)
        for j, name in enumerate(roi_names):
            switch_sum[name] = switch_sum.get(name, 0.0) + per_scan[j]
            switch_count[name] = switch_count.get(name, 0) + 1
    if switch_agg == "sum":
        switch_stat = dict(switch_sum)  # total count across all scans, no averaging
    else:
        switch_stat = {name: switch_sum[name] / switch_count[name] for name in switch_sum}

    for net in networks:
        rois = roi_by_net[net]
        if len(rois) >= MIN_FOR_SPLIT:
            ranked = sorted(rois, key=lambda r: switch_stat[r], reverse=True)
            specs[f"{net}_top"] = dict(kind="within", node_list=ranked[:N_SELECT])
            specs[f"{net}_bottom"] = dict(kind="within", node_list=ranked[-N_SELECT:])
        else:
            specs[net] = dict(kind="within", node_list=rois)
    return specs


def build_pooled_matrix(spec, scans, net_of_roi, vertex_counts):
    """Returns (pooled_01_df, scan_T) for one model spec. pooled_01_df is
    {0,1}-valued (n_nodes, total_T), scan_T is {fn: T} for later per-scan slicing."""
    if spec["kind"] == "within":
        node_list = spec["node_list"]
        pieces, scan_T = [], {}
        for fn, (roi_names, x) in scans.items():
            idx = [list(roi_names).index(n) for n in node_list]
            b = zscore_binarize(x[:, idx])  # (T, len(node_list))
            sub01 = ((b + 1) / 2).astype(int)
            pieces.append(sub01.T)
            scan_T[fn] = sub01.shape[0]
        pooled = pd.DataFrame(np.concatenate(pieces, axis=1), index=node_list)
        pooled.columns = range(pooled.shape[1])
        return pooled, scan_T

    # between-network: vertex-count-weighted average per network, per scan,
    # THEN z-score/binarize the resulting network-level continuous series.
    networks = spec["network_names"]
    pieces, scan_T = [], {}
    for fn, (roi_names, x) in scans.items():
        net_x = np.empty((x.shape[0], len(networks)), dtype=np.float64)
        for j, net in enumerate(networks):
            mask = np.array([net_of_roi.get(r) == net for r in roi_names])
            w = vertex_counts[mask]
            net_x[:, j] = np.average(x[:, mask], axis=1, weights=w)
        b = zscore_binarize(net_x)
        sub01 = ((b + 1) / 2).astype(int)
        pieces.append(sub01.T)
        scan_T[fn] = sub01.shape[0]
    pooled = pd.DataFrame(np.concatenate(pieces, axis=1), index=networks)
    pooled.columns = range(pooled.shape[1])
    return pooled, scan_T


def parse_fn(fn):
    m = re.search(r"(sub-PC\d+)_(ses-\d+)", fn)
    return m.group(1), m.group(2)


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


# The per-model FDR family: the 3 reported metrics. Raw (uncorrected) paired stats are
# still computed for every metric (basin frequencies, max_basin_occ, occ_entropy,
# n_transitions, ...) for descriptive purposes, but only these 3 enter the BH-FDR
# correction. Mean energy is used rather than the energy sum, which depends on run length.
MAIN_METRICS = ["n_distinct_states", "transition_rate", "energy_trace_mean"]


def compute_paired_stats(dyn, model_name, out_dir, fdr_metrics=MAIN_METRICS):
    """Paired ses-01 vs ses-02 stats computed for every metric in dyn, with
    BH-FDR correction applied only within the fdr_metrics family (per-model,
    not pooled across models/tasks/networks)."""
    all_metrics = [c for c in dyn.columns
                   if c not in ("scan_file", "subject", "session", "n_frames")]
    counts = dyn.groupby("subject")["session"].nunique()
    paired_subj = counts[counts == 2].index
    paired = dyn[dyn.subject.isin(paired_subj)]
    wide = paired.pivot(index="subject", columns="session", values=all_metrics)

    stat_rows = []
    for m in all_metrics:
        x1 = wide[(m, "ses-01")].values
        x2 = wide[(m, "ses-02")].values
        diff = x2 - x1
        sd = diff.std(ddof=1)
        if sd == 0 or np.isnan(sd):
            t, p_t, w_stat, p_w, dz = np.nan, np.nan, np.nan, np.nan, np.nan
        else:
            t, p_t = stats.ttest_rel(x2, x1)
            try:
                w_stat, p_w = stats.wilcoxon(x2, x1)
            except ValueError:
                w_stat, p_w = np.nan, np.nan
            dz = diff.mean() / sd
        stat_rows.append(dict(model=model_name, metric=m, n_pairs=len(x1),
                               mean_ses01=x1.mean(), mean_ses02=x2.mean(),
                               mean_diff=diff.mean(), cohens_dz=dz, t=t,
                               p_ttest=p_t, p_wilcoxon=p_w))
    stat_df = pd.DataFrame(stat_rows)

    in_family = stat_df["metric"].isin(fdr_metrics)
    valid = in_family & stat_df["p_ttest"].notna()
    stat_df.loc[valid, "p_ttest_fdr"] = bh_fdr(stat_df.loc[valid, "p_ttest"].values)
    stat_df.loc[valid, "p_wilcoxon_fdr"] = bh_fdr(stat_df.loc[valid, "p_wilcoxon"].values)
    stat_df.to_csv(os.path.join(out_dir, "paired_stats.csv"), index=False)
    return stat_df


def run_one_model(model_name, spec, scans, net_of_roi, vertex_counts, out_dir,
                   make_figures=True):
    os.makedirs(out_dir, exist_ok=True)
    pooled, scan_T = build_pooled_matrix(spec, scans, net_of_roi, vertex_counts)
    n_nodes = pooled.shape[0]
    print(f"[{model_name}] n_nodes={n_nodes}, pooled_T={pooled.shape[1]}")

    h, W, acc1, acc2 = et.fit_theis(pooled, seed=0)
    graph = ela.calc_basin_graph(h, W, pooled)
    graph = et.relabel_basins_by_state(graph)
    local_min = graph[graph.source == graph.target].sort_values("state_no")
    n_basins = len(local_min)
    state_nos = local_min.state_no.values
    print(f"[{model_name}] n_basins={n_basins}, acc1={acc1:.4f}, acc2={acc2:.4f}")

    D = et.calc_discon_graph_correct(h, W, pooled, graph)

    # ---- landscape-level outputs ----
    h.to_csv(os.path.join(out_dir, "h_field.csv"), header=["h"])
    W.to_csv(os.path.join(out_dir, "W_coupling.csv"))
    local_min_out = local_min[["source", "energy", "state_no"]].reset_index(drop=True)
    basin_sizes = graph.state_no.value_counts().sort_index()
    local_min_out["basin_size"] = local_min_out["state_no"].map(basin_sizes)
    local_min_out.to_csv(os.path.join(out_dir, "local_minima.csv"), index=False)
    D.to_csv(os.path.join(out_dir, "disconnectivity_matrix.csv"))
    with open(os.path.join(out_dir, "fit_summary.json"), "w") as fh:
        json.dump(dict(model=model_name, kind=spec["kind"], n_nodes=int(n_nodes),
                        n_basins=int(n_basins), acc1=float(acc1), acc2=float(acc2),
                        n_scans=len(scans), pooled_T=int(pooled.shape[1]),
                        fitting_method="mem_elapy_modifications.fit_theis (pseudolikelihood + L-BFGS-B)"),
                  fh, indent=2)

    # ---- figures (basin graph excluded) ----
    if make_figures:
        cwd = os.getcwd()
        os.chdir(out_dir)
        try:
            ela.plot_local_min(pooled, graph)
            plt.close("all")
            ela.plot_discon_graph(D)
            plt.close("all")
            ela.plot_landscape(D)
            plt.close("all")
            try:
                ela.plot_landscape3d(D)
            except NameError:
                pass
            if os.path.exists("tmp.html"):
                os.replace("tmp.html", "landscape_3d.html")
            freq_all, trans_all, trans2_all = ela.calc_trans(pooled, graph)
            ela.plot_trans(freq_all, trans_all, trans2_all)
            plt.close("all")
        finally:
            os.chdir(cwd)

    # ---- per-scan metrics ----
    rows = []
    for fn, (roi_names, x) in scans.items():
        subject, session = parse_fn(fn)
        T = scan_T[fn]
        if spec["kind"] == "within":
            idx = [list(roi_names).index(n) for n in spec["node_list"]]
            b = zscore_binarize(x[:, idx])
            sub01 = pd.DataFrame(((b + 1) / 2).astype(int).T, index=spec["node_list"])
        else:
            networks = spec["network_names"]
            net_x = np.empty((x.shape[0], len(networks)), dtype=np.float64)
            for j, net in enumerate(networks):
                mask = np.array([net_of_roi.get(r) == net for r in roi_names])
                w = vertex_counts[mask]
                net_x[:, j] = np.average(x[:, mask], axis=1, weights=w)
            b = zscore_binarize(net_x)
            sub01 = pd.DataFrame(((b + 1) / 2).astype(int).T, index=networks)

        freq, trans, trans2 = ela.calc_trans(sub01, graph)
        freq_frac = (freq / T).reindex(state_nos).fillna(0.0)
        p = freq_frac.clip(lower=1e-12)
        p = p / p.sum()
        occ_entropy = -(p * np.log2(p)).sum()
        max_basin_occ = freq_frac.max()

        n_distinct_states = sub01.apply(lambda col: int("".join(col.astype(str)), 2),
                                         axis=0).nunique()
        energy_trace = ela.calc_energy(h, W, sub01)
        energy_trace_sum = energy_trace.sum()
        energy_trace_mean = energy_trace.mean()

        trans_sq = trans.reindex(index=state_nos, columns=state_nos, fill_value=0)
        n_transitions = (trans_sq.values[~np.eye(len(trans_sq), dtype=bool)].sum()
                          if len(trans_sq) > 1 else 0)
        transition_rate = n_transitions / T

        row = dict(scan_file=fn, subject=subject, session=session, n_frames=T,
                   max_basin_occ=float(max_basin_occ), occ_entropy=float(occ_entropy),
                   n_distinct_states=int(n_distinct_states),
                   energy_trace_sum=float(energy_trace_sum),
                   energy_trace_mean=float(energy_trace_mean),
                   n_transitions=int(n_transitions), transition_rate=float(transition_rate))
        for s in state_nos:
            row[f"freq_state{s}"] = float(freq_frac.get(s, 0.0))
        rows.append(row)

    dyn = pd.DataFrame(rows)
    dyn.to_csv(os.path.join(out_dir, "dynamics.csv"), index=False)

    return compute_paired_stats(dyn, model_name, out_dir)
