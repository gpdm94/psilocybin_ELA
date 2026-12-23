"""Shared settings and helpers for the scripts in this folder: paths, labels,
plot style, Benjamini-Hochberg FDR and significance stars."""
from config import PROJECT_ROOT  # machine-specific paths (see config.py)

import numpy as np

# MEM and Ising-temperature outputs
RESULTS_ROOT = (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
                "energy_landscape/elapy_output")

TASKS = ["rest", "meditation", "music", "movie"]
NETWORK_GRID_ORDER = ["Vis", "Default", "DorsAttn", "Cont", "SalVentAttn", "SomMot", "Limbic"]
NETWORK_DISPLAY = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN",
                   "Limbic": "LIM", "Cont": "FPN", "Default": "DMN"}
MEM_METRICS = ["n_distinct_states", "transition_rate", "energy_trace_mean"]
MEM_METRIC_LABELS = {"n_distinct_states": "Distinct states",
                     "transition_rate": "Transition rate",
                     "energy_trace_mean": "Energy mean"}

COND_LABELS = {"ses-01": "Baseline", "ses-02": "Psilocybin"}
COND_COLORS = {"ses-01": "#9bcd9b", "ses-02": "#c9a0dc"}
PUB_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
}


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def sig_stars(p):
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"
