#!/usr/bin/env python3
"""Does the lower between-network mean energy under psilocybin come from more
time in the all-off (0000000) and all-on (1111111) configurations?

For each task: refit the 7-node between-network MEM exactly as the main
analysis (rr.build_pooled_matrix + et.fit_theis(seed=0), final paired
subjects, full-length scans), then per scan compute
  f_ext      fraction of frames in all-off or all-on (also each separately)
  E_mean     mean energy over all frames (must equal the main dynamics.csv)
  E_ext/E_oth mean energy of extreme / non-extreme frames
and decompose E_mean = E_oth + f_ext * (E_ext - E_oth).
Paired Wilcoxon (psilocybin vs baseline) per task.

Output: elapy_output/between_network_extreme_states/{per_scan,summary}.csv
    python mem_between_network_extreme_states.py
"""
from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import atlas_vertex_counts as avc
import mem_model_fitting_and_metrics as rr
from mem_model_fitting_and_metrics import et, ela, zscore_binarize, parse_fn
from mem_schaefer300_data import load_scans, load_schaefer_networks, ATLAS
from run_mem_between_network import filter_scans, FINAL_SUBJECTS_JSON

BASE = (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
        "energy_landscape/elapy_output")


def paired_scans(task):
    """Scans of the subjects with both sessions in this task (full length)."""
    with open(FINAL_SUBJECTS_JSON) as f:
        paired = set(json.load(f)[task])
    return filter_scans(load_scans(task), paired)


OUT = os.path.join(BASE, "between_network_extreme_states")
TASKS = ["rest", "meditation", "music", "movie"]


def main():
    os.makedirs(OUT, exist_ok=True)
    net_of_roi = load_schaefer_networks()
    rows = []
    for task in TASKS:
        scans = paired_scans(task)
        vc = avc.roi_vertex_counts(next(iter(scans.values()))[0], ATLAS)
        spec = rr.build_model_specs(scans, net_of_roi, switch_agg="mean")["between_network"]
        pooled, _ = rr.build_pooled_matrix(spec, scans, net_of_roi, vc)
        h, W, _, _ = et.fit_theis(pooled, seed=0)
        nets = spec["network_names"]
        on = pd.DataFrame(np.ones((len(nets), 1), int), index=nets)
        e_on = float(ela.calc_energy(h, W, on).iloc[0])
        e_off = float(ela.calc_energy(h, W, on * 0).iloc[0])
        for fn, (roi_names, x) in scans.items():
            subject, session = parse_fn(fn)
            net_x = np.empty((x.shape[0], len(nets)))
            for j, net in enumerate(nets):
                mask = np.array([net_of_roi.get(r) == net for r in roi_names])
                net_x[:, j] = np.average(x[:, mask], axis=1, weights=vc[mask])
            sub01 = pd.DataFrame(((zscore_binarize(net_x) + 1) / 2).astype(int).T, index=nets)
            e = ela.calc_energy(h, W, sub01).values
            s = sub01.values.sum(0)
            is_on, is_off = s == len(nets), s == 0
            ext = is_on | is_off
            rows.append(dict(task=task, subject=subject, session=session, n_frames=len(e),
                             f_on=is_on.mean(), f_off=is_off.mean(), f_ext=ext.mean(),
                             E_mean=e.mean(), E_ext=e[ext].mean() if ext.any() else np.nan,
                             E_oth=e[~ext].mean(), E_state_on=e_on, E_state_off=e_off))
        print(f"[{task}] E(all-on)={e_on:.3f} E(all-off)={e_off:.3f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "per_scan.csv"), index=False)

    # validation against the main between-network results
    for task in TASKS:
        main = pd.read_csv(os.path.join(BASE, f"{task}_schaefer300", "between_network", "dynamics.csv"))
        m = d[d.task == task].merge(main[["subject", "session", "energy_trace_mean"]], on=["subject", "session"])
        assert len(m) == (d.task == task).sum(), task
        print(f"[{task}] max |E_mean - main| = {np.abs(m.E_mean - m.energy_trace_mean).max():.2e}")

    out = []
    for task in TASKS:
        t = d[d.task == task].pivot(index="subject", columns="session")
        s1, s2 = sorted(d.session.unique())
        for v in ["f_ext", "f_on", "f_off", "E_mean", "E_oth"]:
            a, b = t[v][s1], t[v][s2]
            ok = a.notna() & b.notna()
            out.append(dict(task=task, measure=v, n=int(ok.sum()), baseline_mean=a[ok].mean(),
                            psilocybin_mean=b[ok].mean(), diff_mean=(b - a)[ok].mean(),
                            p_wilcoxon=wilcoxon(b[ok], a[ok]).pvalue))
        # share of the mean-energy change due to the extreme-state term f_ext*(E_ext-E_oth)
        ext_term = (t.f_ext * (t.E_ext.fillna(0) - t.E_oth))
        dE = (t.E_mean[s2] - t.E_mean[s1]).mean()
        d_ext = (ext_term[s2] - ext_term[s1]).mean()
        out.append(dict(task=task, measure="share_of_dE_from_extreme_term", diff_mean=d_ext / dE,
                        baseline_mean=np.nan, psilocybin_mean=np.nan, n=len(t), p_wilcoxon=np.nan))
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
