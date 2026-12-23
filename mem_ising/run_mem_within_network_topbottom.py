#!/usr/bin/env python3
"""Within-network MEMs of the 10 highest- and 10 lowest-switching ROIs of each network,
all 4 tasks (Figure 2, Figures S6-S8).

Node selection: one switching-rate ranking per network, computed on the paired scans of all
4 tasks pooled, so each model uses the same 10 ROIs in every task. Each model is then fitted
separately per task, on that task's final paired subjects only. Writes
<task>_schaefer300/<network>_<top|bottom>/ and the combined
<task>_schaefer300/top_bottom_paired_stats.csv.
"""

from config import PROJECT_ROOT, ELAPY_PATH  # machine-specific paths (see config.py)
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import atlas_vertex_counts as avc
import mem_model_fitting_and_metrics as rr
from mem_schaefer300_data import load_schaefer_networks, load_scans, ATLAS, TASKS
from mem_model_fitting_and_metrics import parse_fn

NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
TOPBOTTOM_MODELS = [f"{net}_{half}" for net in NETWORKS for half in ["top", "bottom"]]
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

    print("Loading and pooling paired-filtered scans across ALL 4 tasks "
          "for a single cross-task node ranking...", flush=True)
    scans_per_task = {}
    pooled_all_tasks = {}
    for task in TASKS:
        paired_subjects = set(final_subjects[task])
        scans_all = load_scans(task)
        scans = filter_scans(scans_all, paired_subjects)
        scans_per_task[task] = scans
        pooled_all_tasks.update(scans)
        print(f"  {task}: {len(scans)} scans ({len(paired_subjects)} subjects x 2)", flush=True)
    print(f"Pooled total: {len(pooled_all_tasks)} scans across all tasks", flush=True)

    print("\nComputing ONE shared switch-rate ranking per network "
          "(pooled across all 4 tasks)...", flush=True)
    specs = rr.build_model_specs(pooled_all_tasks, net_of_roi, switch_agg="mean")
    shared_specs = {m: specs[m] for m in TOPBOTTOM_MODELS}
    for m in TOPBOTTOM_MODELS:
        print(f"  {m}: {shared_specs[m]['node_list']}", flush=True)

    roi_names0 = next(iter(pooled_all_tasks.values()))[0]
    vertex_counts = avc.roi_vertex_counts(roi_names0, ATLAS)

    for task in TASKS:
        scans = scans_per_task[task]
        root = out_root(task)
        os.makedirs(root, exist_ok=True)
        print(f"\n{'='*20} TASK: {task}  (n_scans={len(scans)}) {'='*20}", flush=True)

        for i, model_name in enumerate(TOPBOTTOM_MODELS, 1):
            t0 = time.time()
            print(f"=== [{task}] [{i}/{len(TOPBOTTOM_MODELS)}] {model_name} ===", flush=True)
            spec = shared_specs[model_name]
            out_dir = os.path.join(root, model_name)
            rr.run_one_model(model_name, spec, scans, net_of_roi, vertex_counts,
                              out_dir, make_figures=True)
            print(f"  [{task}/{model_name}] took {time.time()-t0:.1f}s", flush=True)

        all_stats_paths = [os.path.join(root, m, "paired_stats.csv") for m in TOPBOTTOM_MODELS]
        combined = pd.concat([pd.read_csv(p) for p in all_stats_paths], ignore_index=True)
        combined.to_csv(os.path.join(root, "top_bottom_paired_stats.csv"), index=False)
        print(f"\n[{task}] combined stats rebuilt from {len(all_stats_paths)} per-model files "
              f"({combined.model.nunique()} models, {len(combined)} rows).", flush=True)

    print("\nALL TASKS DONE.")


if __name__ == "__main__":
    main()
