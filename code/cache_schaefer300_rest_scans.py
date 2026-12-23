#!/usr/bin/env python3
"""Schaefer-300 ROI time series for one task, cached for the MEM and CrEn analyses.

Loads the tedana-GLM fsLR32k surface data of every scan, drops the 5 zero-valued dummy
frames and averages the vertices of each ROI. "Schaefer-300" is the cortical subset of the
XCP-D 4S356Parcels atlas (Schaefer-300 cortical + 56 subcortical/cerebellar ROIs); the
surface data are cortex-only, so only the 300 cortical parcels are used. The cache holds one
continuous (not binarized) array per scan, shape (T, 300), plus the ROI names.

Usage: python cache_schaefer300_rest_scans.py --task {rest,meditation,music,movie} [--force]
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tedana_surface as ts
import phase_connectome as pc
from run_tedana_surface_connectome import discover_subjects

ATLAS = "4S356Parcels"
TASKS = ["rest", "meditation", "music", "movie"]
SESSIONS = ["ses-01", "ses-02"]


def cache_path(task):
    return (
        PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
        f"energy_landscape/_cache/{ATLAS}_{task}_scans.npz"
    )


def build_cache(task):
    subjects = discover_subjects()
    roi_names0 = None
    arrays = {}
    for subject in subjects:
        for session in SESSIONS:
            if session == "ses-02" and task in pc.BOLD_EXCLUSIONS.get(subject, set()):
                continue
            mat_path = ts.mat_path(subject, session, task)
            if not os.path.exists(mat_path):
                continue
            surf = ts.load_surface_bold(subject, session, task)
            roi_names, x = ts.parcellate(surf, ATLAS)
            roi_names0 = roi_names
            fn = f"{subject}_{session}_task-{task}"
            arrays[fn] = x
    arrays["roi_names"] = np.array(roi_names0, dtype="<U32")
    return arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, default="rest")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_path = cache_path(args.task)
    if os.path.exists(out_path) and not args.force:
        print(f"Cache already exists at {out_path} -- pass --force to rebuild.")
        return

    print(f"Loading all valid {args.task} scans ({ATLAS} atlas)...")
    arrays = build_cache(args.task)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, **arrays)
    n_scans = len(arrays) - 1
    size_mb = os.path.getsize(out_path) / 1e6
    n_rois = len(arrays["roi_names"])
    print(f"Wrote {n_scans} scans ({n_rois} ROIs) to {out_path} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
