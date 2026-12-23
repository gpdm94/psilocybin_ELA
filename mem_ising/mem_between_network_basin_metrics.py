"""Table S10. Basins and local minima of the between-network energy landscape per task,
and per-scan basin metrics (occupancy, time at the minima, dwell time), compared with the
all-on/all-off result (mem_between_network_extreme_states.py).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import atlas_vertex_counts as avc
import mem_model_fitting_and_metrics as rr
from mem_model_fitting_and_metrics import et, ela, zscore_binarize, parse_fn
from mem_schaefer300_data import load_scans, load_schaefer_networks, ATLAS
from run_mem_between_network import filter_scans, FINAL_SUBJECTS_JSON


def paired_scans(task):
    """Scans of the subjects with both sessions in this task (full length)."""
    with open(FINAL_SUBJECTS_JSON) as f:
        paired = set(json.load(f)[task])
    return filter_scans(load_scans(task), paired)

net_of_roi = load_schaefer_networks()
rows = []
for task in ["rest", "meditation", "music", "movie"]:
    scans = paired_scans(task)
    vc = avc.roi_vertex_counts(next(iter(scans.values()))[0], ATLAS)
    spec = rr.build_model_specs(scans, net_of_roi, switch_agg="mean")["between_network"]
    pooled, _ = rr.build_pooled_matrix(spec, scans, net_of_roi, vc)
    h, W, _, _ = et.fit_theis(pooled, seed=0)
    graph = et.relabel_basins_by_state(ela.calc_basin_graph(h, W, pooled))
    lm = graph[graph.source == graph.target].sort_values("state_no")
    nets = spec["network_names"]
    n = len(nets)
    # state index -> bit pattern (elapy encodes the state as int of the binary string, first node = MSB)
    print(f"\n[{task}] nodes {nets}")
    for _, r in lm.iterrows():
        bits = format(int(r.source), f"0{n}b")
        size = (graph.state_no == r.state_no).sum()
        print(f"  basin {r.state_no}: min state {bits}  E={r.energy:.3f}  basin size {size}/{2**n}")
    basin_of = graph.set_index("source")["state_no"]
    minima = set(lm.source.astype(int))
    for fn, (roi_names, x) in scans.items():
        subject, session = parse_fn(fn)
        net_x = np.empty((x.shape[0], n))
        for j, net in enumerate(nets):
            mask = np.array([net_of_roi.get(r) == net for r in roi_names])
            net_x[:, j] = np.average(x[:, mask], axis=1, weights=vc[mask])
        b = ((zscore_binarize(net_x) + 1) / 2).astype(int)
        idx = b.dot(1 << np.arange(n)[::-1])
        bas = basin_of.reindex(idx).values
        at_min = np.isin(idx, list(minima))
        runs = np.diff(np.flatnonzero(np.diff(np.r_[-1, bas, -1]) != 0))
        row = dict(task=task, subject=subject, session=session, f_at_minima=at_min.mean(),
                   mean_dwell=runs.mean(),
                   f_ext=((b.sum(1) == 0) | (b.sum(1) == n)).mean())
        for s in lm.state_no:
            row[f"occ_basin{s}"] = (bas == s).mean()
            row[f"at_min{s}"] = (idx == int(lm.loc[lm.state_no == s, "source"].iloc[0])).mean()
        rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(PROJECT_ROOT + "/results_phase_connectome/tedana_surface/energy_landscape/elapy_output/between_network_extreme_states/basin_metrics_per_scan.csv", index=False)
for task, g in d.groupby("task", sort=False):
    t = g.pivot(index="subject", columns="session")
    print(f"\n== {task}")
    for v in [c for c in g.columns if c not in ("task", "subject", "session") and g[c].notna().any()]:
        a, b = t[v]["ses-01"], t[v]["ses-02"]
        ok = a.notna() & b.notna()
        diff = b[ok] - a[ok]
        print(f"  {v:14s} base={a[ok].mean():.4f} psi={b[ok].mean():.4f} dz={diff.mean()/diff.std():+.3f} "
              f"p={wilcoxon(b[ok], a[ok]).pvalue:.3g}")
