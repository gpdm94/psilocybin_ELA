"""Map per-ROI values onto the fsLR cortical surface.

Uses the atlas dlabel.nii files of XCP-D (hp008/sourcedata/atlases/tpl-fsLR/), so ROI
membership matches the parcellation, and the HCP S1200 group-average fsLR 32k surface mesh
for the geometry.
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os

import nibabel as nib
import numpy as np
import pandas as pd

ATLAS_DIR = PROJECT_ROOT + "/hp008/sourcedata/atlases/tpl-fsLR"
SURF_DIR = PROJECT_ROOT + "/waveanalysis/atlas"
N_VERTICES = 32492  # fsLR 32k, per hemisphere


def surf_mesh_path(hemi, kind="inflated"):
    h = "L" if hemi in ("L", "left") else "R"
    return os.path.join(SURF_DIR, f"S1200.{h}.{kind}_MSMAll.32k_fs_LR.surf.gii")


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


def roi_values_to_vertices(roi_values, atlas):
    """roi_values: {roi_name: scalar}. Returns {'L': (32492,), 'R': (32492,)}
    float arrays, NaN where a vertex has no value (medial wall, non-cortical
    ROI such as 4S156's subcortex/cerebellum parcels, or an ROI not present in
    roi_values).
    """
    label_by_hemi, name_to_index = load_atlas_vertex_labels(atlas)
    out = {}
    for hemi, label_arr in label_by_hemi.items():
        vals = np.full(N_VERTICES, np.nan)
        for name, v in roi_values.items():
            idx = name_to_index.get(name)
            if idx is None or np.isnan(v):
                continue
            vals[label_arr == idx] = v
        out[hemi] = vals
    return out
