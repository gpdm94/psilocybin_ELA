#!/usr/bin/env python3
"""Schaefer-300 inputs for the MEM scripts: the cached ROI time series of a task
(cache_schaefer300_rest_scans.py) and each ROI's Yeo-7 network label, read from the
4S356Parcels atlas dseg.tsv (network_label column).
"""

from config import PROJECT_ROOT, ELAPY_PATH  # machine-specific paths (see config.py)
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ELAPY_PATH)
import elapy as ela
import mem_elapy_modifications as et
import mem_model_fitting_and_metrics as rr
import mem_random_subset_draws as rp

ATLAS = "4S356Parcels"
TASKS = ["rest", "meditation", "music", "movie"]
ALL_NETWORKS = ["Default", "SomMot", "Vis", "Cont", "DorsAttn", "SalVentAttn", "Limbic"]
DEFAULT_N_DRAWS = 500
DEFAULT_SEED = 42
SCHAEFER_TSV = (PROJECT_ROOT + "/hp008/sourcedata/atlases/tpl-fsLR/"
                "tpl-fsLR_atlas-4S356Parcels_den-91k_dseg.tsv")


def cache_path(task):
    return (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
            f"energy_landscape/_cache/{ATLAS}_{task}_scans.npz")


def out_root(task):
    return (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
            f"energy_landscape/elapy_output/{task}_schaefer300/permutations")


def load_schaefer_networks():
    df = pd.read_csv(SCHAEFER_TSV, sep="\t")
    cortical = df[df["name"].str.startswith(("LH_", "RH_")) & df["network_label"].notna()]
    return dict(zip(cortical["name"], cortical["network_label"]))


def load_scans(task):
    npz = np.load(cache_path(task))
    roi_names = list(npz["roi_names"])
    return {key: (roi_names, npz[key]) for key in npz.files if key != "roi_names"}
