"""Load and parcellate the tedana-GLM fsLR32k surface data.

The surface files (*_desc-optcomGLM_fsLR_32k.mat, MATLAB v7.3) are cortex-only, so only the
cortical ROIs of an atlas are produced. Scan exclusions come from
phase_connectome.BOLD_EXCLUSIONS, ROI vertex labels from surface_plot.
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_connectome as pc
import surface_plot as sp

TEDANA_BASE = PROJECT_ROOT + "/ds006110-1.2.1/derivatives/tedana-0.0.12-GLM"
N_DUMMY = 5  # first 5 frames of every run are all-zero placeholders (dummy scans)
TR = 0.91


def func_dir(subject, session, task):
    return os.path.join(TEDANA_BASE, subject, session, "func", f"task-{task}")


def mat_path(subject, session, task):
    return os.path.join(
        func_dir(subject, session, task),
        f"{subject}_{session}_task-{task}_run-1_desc-optcomGLM_fsLR_32k.mat",
    )


def load_surface_bold(subject, session, task):
    """Returns {'L': (T-5, 32492), 'R': (T-5, 32492)} float64 arrays, with the
    first N_DUMMY (all-zero placeholder) frames dropped."""
    path = mat_path(subject, session, task)
    with h5py.File(path, "r") as f:
        lh = np.asarray(f["data_dtseries"]["lh"], dtype=np.float64)
        rh = np.asarray(f["data_dtseries"]["rh"], dtype=np.float64)
    return {"L": lh[N_DUMMY:], "R": rh[N_DUMMY:]}


def eligible_subjects(all_subjects, task, require_sessions=("ses-01", "ses-02")):
    """Same contract as phase_connectome.eligible_subjects (same
    BOLD_EXCLUSIONS), checking for the tedana .mat file instead of a TSV."""
    out = []
    for subject in all_subjects:
        if "ses-02" in require_sessions and task in pc.BOLD_EXCLUSIONS.get(subject, set()):
            continue
        if all(os.path.exists(mat_path(subject, session, task)) for session in require_sessions):
            out.append(subject)
    return sorted(out)


def cortical_roi_order(atlas):
    """(roi_names, index_by_hemi): roi_names sorted by the atlas's own dseg.tsv
    index, restricted to the ROIs that actually appear on the cortical surface
    (i.e. excluding a 4S atlas's subcortical/cerebellar rows, which never
    appear in a CORTEX_LEFT/RIGHT structure). index_by_hemi maps each kept ROI
    name to (hemi, label_index) for use by parcellate()."""
    label_by_hemi, name_to_index = sp.load_atlas_vertex_labels(atlas)
    cortical_idx = {}
    for hemi, arr in label_by_hemi.items():
        for idx in np.unique(arr):
            if idx != 0:
                cortical_idx[idx] = hemi

    kept = [(idx, name) for name, idx in name_to_index.items() if idx in cortical_idx]
    kept.sort(key=lambda t: t[0])
    roi_names = np.array([name for _, name in kept], dtype=str)
    index_by_hemi = {name: (cortical_idx[idx], idx) for idx, name in kept}
    return roi_names, index_by_hemi, label_by_hemi


def parcellate(surf_data, atlas):
    """surf_data: {'L': (T, 32492), 'R': (T, 32492)} (already dummy-trimmed,
    NOT yet band-passed -- filtering happens after parcellation, see
    phase_connectome.bandpass; both are linear, so the order does not change the
    result, and filtering after parcellation is far cheaper).

    Returns (roi_names, X) with X shape (T, n_cortical_parcels), columns
    ordered by the atlas's own dseg.tsv index (same order/names hp008 uses for
    the shared cortical ROIs).
    """
    roi_names, index_by_hemi, label_by_hemi = cortical_roi_order(atlas)
    T = next(iter(surf_data.values())).shape[0]
    X = np.empty((T, len(roi_names)), dtype=np.float64)
    for col, name in enumerate(roi_names):
        hemi, idx = index_by_hemi[name]
        mask = label_by_hemi[hemi] == idx
        X[:, col] = surf_data[hemi][:, mask].mean(axis=1)
    return roi_names, X


def roi_vertex_counts(roi_names, atlas):
    """(n_roi,) vertex count per name, via cortical_roi_order(atlas)'s own
    vertex masks. roi_names may be any subset/order of the atlas's full ROI
    list (e.g. after GORDON_DROP_ROIS/NaN-ROI exclusion) -- each name is
    looked up independently, not assumed contiguous/sorted."""
    _, index_by_hemi, label_by_hemi = cortical_roi_order(atlas)
    counts = np.empty(len(roi_names), dtype=np.float64)
    for i, name in enumerate(roi_names):
        hemi, idx = index_by_hemi[name]
        counts[i] = int((label_by_hemi[hemi] == idx).sum())
    return counts


def network_time_series(roi_names, x, atlas, networks):
    """One time series per network: a vertex-count-weighted average of x's
    ROI columns, grouped by `networks` -- exactly equal to directly
    averaging every surviving vertex in the network. parcellate() already
    gives each ROI's own mean as a plain, unweighted vertex average; a
    weighted average of ROI means (weights = each ROI's own vertex count)
    is algebraically the two-stage form of one overall vertex mean, since
    every cortical vertex belongs to exactly one (non-overlapping) ROI.
    A ROI already excluded from roi_names (dropped/NaN, upstream of this
    call) contributes zero vertices here too, by construction -- network-
    and ROI-level analyses are always built from the same surviving-ROI
    set, never two different ones.

    This is the vertex-averaged analog of the reference DICE paper's
    (Maksymchuk et al. 2026) spatially-constrained-ICA back-reconstruction
    -- one time course per network BEFORE any correlation step -- as
    opposed to phase_connectome.network_summary's block-average of an
    ALREADY-COMPUTED ROI x ROI correlation matrix (which remains the right
    tool for this project's phase-based measures; see that function's own
    docstring). See run_dice_tedana_surface.windowed_fnc_for_scan for the
    caller that needs this distinction.

    x: (T, n_roi), same column order as roi_names. networks: (n_roi,)
    network label per roi_names entry, e.g. from
    compute_plv_significance.get_networks(roi_names, atlas).

    Returns (net_names, net_x): net_names = sorted(set(networks)) as an
    ndarray (same ordering convention as phase_connectome.network_summary);
    net_x shape (T, n_net).
    """
    weights = roi_vertex_counts(roi_names, atlas)
    net_names = np.array(sorted(set(networks)), dtype=str)
    net_x = np.empty((x.shape[0], len(net_names)), dtype=np.float64)
    for j, net in enumerate(net_names):
        mask = networks == net
        net_x[:, j] = np.average(x[:, mask], axis=1, weights=weights[mask])
    return net_names, net_x
