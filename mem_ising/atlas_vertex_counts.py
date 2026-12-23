"""Vertex count of each Schaefer-300 cortical ROI on the fsLR 32k surface.

The between-network MEM averages ROI time series into one signal per Yeo network,
weighting each ROI by its number of surface vertices. This is the only atlas
information the MEM and Ising code needs beyond the parcellated time series.
Functions copied unchanged from the project's surface_plot.py and tedana_surface.py.
"""
from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os

import nibabel as nib
import numpy as np
import pandas as pd

ATLAS_DIR = PROJECT_ROOT + "/hp008/sourcedata/atlases/tpl-fsLR"
N_VERTICES = 32492  # fsLR 32k, per hemisphere


def load_atlas_vertex_labels(atlas):
    """Per-hemisphere (32492,) int arrays of ROI label index (0 = unassigned:
    medial wall, or a grayordinate this atlas doesn't cover e.g. subcortex),
    plus the {roi_name: label_index} mapping from the atlas's own dseg.tsv.

    Handles both grayordinate space conventions seen across atlases: Gordon's
    dlabel already has one row per full 32k-mesh vertex per hemisphere; 4S156's
    (and other 4S atlases') dlabel is trimmed to cortical-ribbon grayordinates
    only, with the BrainModelAxis's `.vertex` giving the mapping back onto full
    mesh vertex indices (same pattern as waveanalysis/code/wave_lib.py's
    load_hemi) -- medial wall vertices are simply left at 0 either way.
    """
    dlabel_path = os.path.join(ATLAS_DIR, f"tpl-fsLR_atlas-{atlas}_den-91k_dseg.dlabel.nii")
    tsv_path = os.path.join(ATLAS_DIR, f"tpl-fsLR_atlas-{atlas}_den-91k_dseg.tsv")

    img = nib.load(dlabel_path)
    data = np.asarray(img.dataobj).squeeze().astype(np.int64)
    bm_axis = img.header.get_axis(1)

    label_by_hemi = {}
    for name, sl, bm in bm_axis.iter_structures():
        if name == "CIFTI_STRUCTURE_CORTEX_LEFT":
            hemi = "L"
        elif name == "CIFTI_STRUCTURE_CORTEX_RIGHT":
            hemi = "R"
        else:
            continue  # not on the cortical surface mesh (e.g. subcortex/cerebellum)
        full = np.zeros(N_VERTICES, dtype=np.int64)
        full[bm.vertex] = data[sl]
        label_by_hemi[hemi] = full

    tsv = pd.read_csv(tsv_path, sep="\t")
    name_to_index = dict(zip(tsv["name"], tsv["index"]))
    return label_by_hemi, name_to_index


def cortical_roi_order(atlas):
    """(roi_names, index_by_hemi): roi_names sorted by the atlas's own dseg.tsv
    index, restricted to the ROIs that actually appear on the cortical surface
    (i.e. excluding a 4S atlas's subcortical/cerebellar rows, which never
    appear in a CORTEX_LEFT/RIGHT structure). index_by_hemi maps each kept ROI
    name to (hemi, label_index) for use by parcellate()."""
    label_by_hemi, name_to_index = load_atlas_vertex_labels(atlas)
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
