#!/usr/bin/env python3
"""Between-network MEM (the 7 Yeo networks as nodes), all 4 tasks.

For each task, the scans of the final paired subjects (both sessions usable,
final_paired_subjects.json) are pooled into one model fit. Writes
<task>_schaefer300/between_network/ (dynamics.csv, paired_stats.csv, fit and figures).
"""

from config import PROJECT_ROOT, ELAPY_PATH  # machine-specific paths (see config.py)
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import atlas_vertex_counts as avc
import mem_model_fitting_and_metrics as rr
from mem_schaefer300_data import load_schaefer_networks, load_scans, ATLAS, TASKS
from mem_model_fitting_and_metrics import parse_fn

NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
# Only the between-network model. The top/bottom-switching models reported in the
# manuscript come from run_mem_within_network_topbottom.py (one node ranking shared across tasks).
ALL_MODELS = ["between_network"]
FINAL_SUBJECTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_paired_subjects.json")


def out_root(task):
    return (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
            f"energy_landscape/elapy_output/{task}_schaefer300")


def filter_scans(scans, paired_subjects):
    out = {}
    for fn, (roi_names, x) in scans.items():
        subject, _ = parse_fn(fn)
        if subject in paired_subjects:
            out[fn] = (roi_names, x)
    return out


def main():
    with open(FINAL_SUBJECTS_JSON) as f:
        final_subjects = json.load(f)

    net_of_roi = load_schaefer_networks()

    for task in TASKS:
        paired_subjects = set(final_subjects[task])
        print(f"\n{'='*20} TASK: {task}  (n_paired={len(paired_subjects)}) {'='*20}", flush=True)
        root = out_root(task)
        os.makedirs(root, exist_ok=True)

        print(f"Loading cached {task} scans (Schaefer-300)...", flush=True)
        scans_all = load_scans(task)
        scans = filter_scans(scans_all, paired_subjects)
        print(f"  {len(scans)} scans used (of {len(scans_all)} available) "
              f"= {len(paired_subjects)} subjects x 2 sessions", flush=True)

        roi_names0, _ = next(iter(scans.values()))
        vertex_counts = avc.roi_vertex_counts(roi_names0, ATLAS)

        print("Building model specs (switch-rate ranking per network, paired-only pool)...", flush=True)
        specs = rr.build_model_specs(scans, net_of_roi, switch_agg="mean")

        for i, model_name in enumerate(ALL_MODELS, 1):
            t0 = time.time()
            print(f"\n=== [{task}] [{i}/{len(ALL_MODELS)}] {model_name} ===", flush=True)
            spec = specs[model_name]
            out_dir = os.path.join(root, model_name)
            rr.run_one_model(model_name, spec, scans, net_of_roi, vertex_counts,
                              out_dir, make_figures=True)
            print(f"  [{task}/{model_name}] took {time.time()-t0:.1f}s", flush=True)

    print("\nALL TASKS DONE.")


if __name__ == "__main__":
    main()
