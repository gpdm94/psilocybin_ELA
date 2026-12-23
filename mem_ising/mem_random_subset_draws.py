#!/usr/bin/env python3
"""Random-subset MEM analysis of one network (after Theis et al.): repeatedly draw 10 ROIs
without replacement, fit a MEM per draw, and summarize the psilocybin effect over draws
(mean and SD of Cohen's dz, and the proportion of draws with a significant Wilcoxon test in
each direction, uncorrected).

Per draw it keeps the node list, the local minima (state, energy, basin size), the fitted
h and J, and the per-subject, per-session metrics, so any draw can be examined later
without refitting. A fixed master seed makes the sequence of draws reproducible.
"""

from config import PROJECT_ROOT, ELAPY_PATH  # machine-specific paths (see config.py)
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import elapy as ela
import mem_elapy_modifications as et
import mem_model_fitting_and_metrics as rr

N_SELECT = 10
ENUMERATE_THRESHOLD = 100_000  # if C(n_rois, N_SELECT) is at most this, enumerate all
                                # combos and sample n_draws of them WITHOUT replacement,
                                # so no two draws can ever repeat the same node-set --
                                # otherwise (huge combo counts) independent per-draw
                                # sampling is used since the collision probability is
                                # already negligible there (birthday-paradox math).
METRICS = ["max_basin_occ", "occ_entropy", "n_distinct_states",
           "energy_trace_sum", "energy_trace_mean", "n_transitions", "transition_rate"]
OUT_ROOT_TEMPLATE = (PROJECT_ROOT + "/results_phase_connectome/"
                      "tedana_surface/energy_landscape/elapy_output/{task}_glasser_cabnp/permutations")
DEFAULT_SEED = 42
PERMUTATION_NETWORKS = ["Default", "Visual2", "Cingulo-Opercular", "Frontoparietal",
                        "Somatomotor", "Language", "Dorsal-Attention", "Auditory"]


def one_draw_stats(node_list, scans, seed):
    """Returns (draw_result, local_min_rows, h_rows, W_rows, per_subject_rows)."""
    spec = dict(kind="within", node_list=node_list)
    pooled, scan_T = rr.build_pooled_matrix(spec, scans, None, None)
    h, W, acc1, acc2 = et.fit_theis(pooled, seed=seed)
    graph = ela.calc_basin_graph(h, W, pooled)
    graph = et.relabel_basins_by_state(graph)
    local_min = graph[graph.source == graph.target].sort_values("state_no")
    state_nos = local_min.state_no.values

    basin_sizes = graph.state_no.value_counts().sort_index()
    local_min_rows = [dict(source=int(r.source), energy=float(r.energy),
                            state_no=int(r.state_no), basin_size=int(basin_sizes[r.state_no]))
                      for r in local_min.itertuples()]
    h_rows = [dict(node=n, h_value=float(v)) for n, v in h.items()]
    W_rows = [dict(node_i=i, node_j=j, W_value=float(W.loc[i, j]))
              for idx_i, i in enumerate(W.index) for j in W.columns[idx_i + 1:]]

    per_subject_rows = []
    rows = []
    for fn, (roi_names, x) in scans.items():
        T = scan_T[fn]
        idx = [list(roi_names).index(n) for n in node_list]
        b = rr.zscore_binarize(x[:, idx])
        sub01 = pd.DataFrame(((b + 1) / 2).astype(int).T, index=node_list)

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

        subject, session = rr.parse_fn(fn)
        row = dict(subject=subject, session=session,
                   max_basin_occ=float(max_basin_occ), occ_entropy=float(occ_entropy),
                   n_distinct_states=int(n_distinct_states),
                   energy_trace_sum=float(energy_trace_sum),
                   energy_trace_mean=float(energy_trace_mean),
                   n_transitions=int(n_transitions), transition_rate=float(transition_rate))
        rows.append(row)
        per_subject_rows.append(row)
    dyn = pd.DataFrame(rows)

    counts = dyn.groupby("subject")["session"].nunique()
    paired_subj = counts[counts == 2].index
    paired = dyn[dyn.subject.isin(paired_subj)]
    wide = paired.pivot(index="subject", columns="session", values=METRICS)

    draw_result = dict(node_list=",".join(node_list), n_basins=len(state_nos),
                        acc1=acc1, acc2=acc2)
    for m in METRICS:
        x1 = wide[(m, "ses-01")].values
        x2 = wide[(m, "ses-02")].values
        diff = x2 - x1
        sd = diff.std(ddof=1)
        if sd == 0 or np.isnan(sd):
            dz, p_w = np.nan, np.nan
        else:
            dz = diff.mean() / sd
            try:
                _, p_w = stats.wilcoxon(x2, x1)
            except ValueError:
                p_w = np.nan
        draw_result[f"{m}__dz"] = dz
        draw_result[f"{m}__p_wilcoxon"] = p_w
    return draw_result, local_min_rows, h_rows, W_rows, per_subject_rows


def run_permutations(network, n_draws, scans, net_of_roi, seed0):
    roi_names0 = next(iter(scans.values()))[0]
    rois = [r for r in roi_names0 if net_of_roi.get(r) == network]
    assert len(rois) >= N_SELECT, (
        f"{network} has only {len(rois)} ROIs (< {N_SELECT}) -- not eligible for "
        f"permutation at all; use the single fixed-node-set model from the main run instead.")

    n_combos = int(comb(len(rois), N_SELECT, exact=True))
    if n_combos <= n_draws:
        # Exhaustive: fewer possible combinations than requested draws, so just
        # run all of them instead of sampling with an arbitrarily lower effective N.
        print(f"[{network}] {len(rois)} ROIs -> only {n_combos} possible {N_SELECT}-node "
              f"subsets (<= requested {n_draws}): running ALL of them exhaustively, not a random sample")
        node_lists = [list(c) for c in itertools.combinations(rois, N_SELECT)]
    elif n_combos <= ENUMERATE_THRESHOLD:
        # Small enough to enumerate explicitly: sample n_draws of the actual
        # combos WITHOUT replacement, so draws can never repeat the same
        # node-set (unlike independently calling rng.choice(rois, ...) once per
        # draw, which has a real collision chance here -- e.g. for a 15-ROI
        # network, C(15,10)=3003 is close enough to 500 draws that ~6.6% of
        # draws collided in practice when this wasn't guarded against).
        print(f"[{network}] {len(rois)} ROIs -> {n_combos} possible {N_SELECT}-node subsets "
              f"(<= enumerate threshold {ENUMERATE_THRESHOLD}): enumerating and sampling "
              f"{n_draws} WITHOUT replacement (master seed={seed0})")
        all_combos = list(itertools.combinations(rois, N_SELECT))
        rng = np.random.default_rng(seed0)
        idx = rng.choice(len(all_combos), size=n_draws, replace=False)
        node_lists = [list(all_combos[i]) for i in idx]
    else:
        print(f"[{network}] {len(rois)} ROIs available, drawing {n_draws} x {N_SELECT}-node "
              f"random subsets (master seed={seed0})")
        rng = np.random.default_rng(seed0)
        node_lists = [list(rng.choice(rois, size=N_SELECT, replace=False)) for _ in range(n_draws)]

    draw_rows, local_min_all, h_all, W_all, per_subject_all = [], [], [], [], []
    for i, node_list in enumerate(node_lists):
        try:
            res, local_min_rows, h_rows, W_rows, per_subject_rows = one_draw_stats(
                node_list, scans, seed=seed0 * 10000 + i)
            res["draw"] = i
            draw_rows.append(res)
            for r in local_min_rows:
                r["draw"] = i
                local_min_all.append(r)
            for r in h_rows:
                r["draw"] = i
                h_all.append(r)
            for r in W_rows:
                r["draw"] = i
                W_all.append(r)
            for r in per_subject_rows:
                r["draw"] = i
                per_subject_all.append(r)
        except Exception as e:
            print(f"  draw {i} FAILED: {e}")
        if (i + 1) % 100 == 0:
            print(f"  [{network}] {i + 1}/{len(node_lists)} draws done", flush=True)
    return (pd.DataFrame(draw_rows), pd.DataFrame(local_min_all),
            pd.DataFrame(h_all), pd.DataFrame(W_all), pd.DataFrame(per_subject_all))


def summarize(draws_df, network):
    rows = []
    for m in METRICS:
        dz = draws_df[f"{m}__dz"].dropna()
        pw = draws_df[f"{m}__p_wilcoxon"].dropna()
        mean_dz = dz.mean()
        sign = np.sign(mean_dz) if mean_dz != 0 else 1
        sig_same_dir = ((pw < 0.05) & (np.sign(draws_df.loc[pw.index, f"{m}__dz"]) == sign)).mean()
        sig_any_dir = (pw < 0.05).mean()
        rows.append(dict(network=network, metric=m, n_draws_valid=len(dz),
                          mean_dz=mean_dz, sd_dz=dz.std(ddof=1),
                          pct_significant_same_direction=100 * sig_same_dir,
                          pct_significant_any_direction=100 * sig_any_dir))
    return pd.DataFrame(rows)
