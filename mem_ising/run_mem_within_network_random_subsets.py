#!/usr/bin/env python3
"""Random-subset MEMs: 500 random 10-ROI subsets per network and task (Figure 3,
Figures S9-S11).

Uses only the scans of the final paired subjects of each task (final_paired_subjects.json),
both for the model fit and for the per-scan metrics. Writes, per task, in
<task>_schaefer300/permutations/: <network>_draws.csv, _summary.csv,
_per_subject_values.csv, _local_minima.csv, _h_field.csv, _W_coupling.csv, and
permutation_summary_combined.csv.
"""

from config import ELAPY_PATH  # machine-specific paths (see config.py)
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import mem_random_subset_draws as rp
from mem_schaefer300_data import load_scans, load_schaefer_networks, out_root, DEFAULT_SEED

TASKS = ["rest", "meditation", "music", "movie"]
NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
N_DRAWS = 500
FINAL_SUBJECTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_paired_subjects.json")


def filter_scans(scans, paired_subjects):
    from mem_model_fitting_and_metrics import parse_fn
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
        print(f"\n{'='*20} TASK: {task}  (n_paired={len(paired_subjects)}) {'='*20}")
        scans_all = load_scans(task)
        scans = filter_scans(scans_all, paired_subjects)
        n_scans_used = len(scans)
        print(f"  {n_scans_used} scans used (of {len(scans_all)} available) "
              f"= {len(paired_subjects)} subjects x 2 sessions")

        root = out_root(task)
        os.makedirs(root, exist_ok=True)

        all_summaries = []
        for network in NETWORKS:
            print(f"  [{network}] running {N_DRAWS} draws...")
            draws_df, local_min_df, h_df, W_df, per_subject_df = rp.run_permutations(
                network, N_DRAWS, scans, net_of_roi, seed0=DEFAULT_SEED)
            draws_df.to_csv(f"{root}/{network}_draws.csv", index=False)
            h_df.to_csv(f"{root}/{network}_h_field.csv", index=False)
            W_df.to_csv(f"{root}/{network}_W_coupling.csv", index=False)
            local_min_df.to_csv(f"{root}/{network}_local_minima.csv", index=False)
            per_subject_df.to_csv(f"{root}/{network}_per_subject_values.csv", index=False)
            summary = rp.summarize(draws_df, network)
            summary.to_csv(f"{root}/{network}_summary.csv", index=False)
            all_summaries.append(summary)
            print(f"  [{network}] done")

        combined = pd.concat(all_summaries, ignore_index=True)
        combined.to_csv(f"{root}/permutation_summary_combined.csv", index=False)
        print(f"[{task}] done")

    print("\nALL TASKS DONE.")


if __name__ == "__main__":
    main()
