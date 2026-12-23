"""Band-pass filter and phase utilities, and the hand-curated scan exclusions.

Used here for bandpass() (zero-phase Butterworth, for the band-pass CrEn variants),
BOLD_EXCLUSIONS (high-motion scans, matching Supplementary Table 2 of the dataset paper) and
network_labels_schaefer() (Yeo-7 label of each Schaefer ROI).
Also computes ROI x ROI phase connectivity (FC, PLV, dPLI, pTE) from band-passed Hilbert
phase; dPLI and pTE matrices are signed from the row ROI's point of view (M = -M.T).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert

HP008_BASE = PROJECT_ROOT + "/hp008"
TASKS = ["rest", "meditation", "music", "movie"]

# Official Supplementary Table 2, 41597_2026_7312_MOESM1_ESM.pdf ("Suggested
# exclusions based on head motion and PCA analysis of BOLD MRIQC metrics"),
# BOLD / psilocybin-session (ses-02) rows only. Cross-validated against this
# project's own independent mean_fd check: sub-PC003 independently stood out
# as the worst motion outlier in the raw QC numbers, consistent with its
# all-4-tasks exclusion here.
BOLD_EXCLUSIONS = {
    "sub-PC003": {"rest", "meditation", "music", "movie"},
    "sub-PC007": {"rest", "meditation", "music", "movie"},
    "sub-PC005": {"music"},
    "sub-PC010": {"music"},
    "sub-PC022": {"music", "movie"},
    "sub-PC230": {"movie", "music"},
    # NOT from the official Supplementary Table 2 above -- found independently
    # during the energy-landscape work: sub-PC215's rest/ses-02 scan has only
    # 189 TRs vs 499 for every other rest scan in the dataset (confirmed the
    # only such anomaly; not a QC/motion issue, a scan-length truncation).
    "sub-PC215": {"rest"},
    # Same kind of finding, found later: sub-PC230's music/ses-02 scan has
    # only 471 TRs vs a median of 723 across all 121 music scans (confirmed
    # the only scan below 500 TRs there) -- a scan-length truncation, not a
    # motion issue, added to the existing movie-task entry above.
}

# Fixed drop-list for the Gordon atlas: derived by applying BOLD_EXCLUSIONS
# first (dropping the officially-flagged high-motion ses-02 scans), then
# checking NaN/zero-coverage status across all 4 tasks and both sessions for
# the full sample (492 scans, 65 subjects). All 6 are in Gordon's "None"
# network (parcels whose community was eliminated -- <=5 parcels -- during
# the atlas's own original network-detection procedure, i.e. inherently
# marginal territory). Applied uniformly to every subject (not per-scan
# data-driven) so every Gordon connectome has the same 333-6=327 ROIs.
GORDON_DROP_ROIS = ["L_None_2", "L_None_3", "L_None_20",
                     "R_None_23", "R_None_46", "R_None_47"]


def eligible_subjects(all_subjects, task, require_sessions=("ses-01", "ses-02"),
                       base=HP008_BASE, atlas="4S156Parcels"):
    """Subjects with all of `require_sessions` present for `task` (checked via
    the atlas's parcellated timeseries TSV existing on disk) and not excluded
    for `task` per BOLD_EXCLUSIONS (ses-02 exclusions only -- require_sessions
    not containing "ses-02" makes the exclusion check a no-op).

    Returns a sorted list of eligible subject IDs.
    """
    out = []
    for subject in all_subjects:
        if "ses-02" in require_sessions and task in BOLD_EXCLUSIONS.get(subject, set()):
            continue
        ok = True
        for session in require_sessions:
            path = os.path.join(
                base, subject, session, "func",
                f"{subject}_{session}_task-{task}_run-1_space-fsLR_"
                f"atlas-{atlas}_stat-mean_timeseries.tsv",
            )
            if not os.path.exists(path):
                ok = False
                break
        if ok:
            out.append(subject)
    return sorted(out)


def bandpass(x, tr, lo=0.01, hi=0.1, order=4):
    """Zero-phase Butterworth band-pass, per-column. x: (T, n_parcels)."""
    fs = 1.0 / tr
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def analytic_phase(x):
    """Instantaneous phase via the Hilbert transform. x: (T, n_parcels) -> (T, n_parcels)."""
    return np.angle(hilbert(x, axis=0))


def fc_matrix(x):
    """Pearson correlation between every pair of columns. x: (T, n_parcels) band-passed signal."""
    return np.corrcoef(x.T)


def plv_matrix(phase):
    """Phase-locking value, all pairs: PLV_ij = | mean_t exp(i*(phase_i - phase_j)) |.

    Symmetric by construction (|G_ij| == |G_ji|).
    """
    z = np.exp(1j * phase)  # (T, n_parcels)
    g = (z.conj().T @ z) / phase.shape[0]  # (n_parcels, n_parcels)
    return np.abs(g)


def dpli_matrix(phase, block=64):
    """Centred directed phase-lag index, all pairs.

    D[i, j] = mean_t( sign( sin(phase_i - phase_j) ) ), i.e. the draft's
    ``2*dPLI - 1``. Positive means parcel i's phase runs ahead of parcel j's.
    Antisymmetric: D = -D.T.

    Computed directly from sin(phase_i - phase_j) rather than the complex
    Gram-matrix shortcut, to match the draft's definition literally. Blocked
    over columns to avoid an (n_parcels, n_parcels, T) intermediate.
    """
    T, n = phase.shape
    D = np.zeros((n, n), dtype=np.float64)
    for start in range(0, n, block):
        stop = min(start + block, n)
        # phase[:, start:stop, None] - phase[:, None, :] -> (T, blk, n)
        diff = phase[:, start:stop, None] - phase[:, None, :]
        D[start:stop, :] = np.mean(np.sign(np.sin(diff)), axis=0)
    np.fill_diagonal(D, 0.0)
    return D


def _equipopulated_bins(phase, n_bins=8):
    """Per-column rank-based bin indices in [0, n_bins), balanced regardless of
    the marginal phase distribution (standard for phase transfer entropy)."""
    T, n = phase.shape
    order = np.argsort(phase, axis=0, kind="stable")
    ranks = np.empty_like(order)
    cols = np.arange(n)[None, :]
    ranks[order, cols] = np.arange(T)[:, None]
    bins = (ranks * n_bins) // T
    return np.clip(bins, 0, n_bins - 1).astype(np.int64)


def _transfer_entropy(x_bins, y_bins, n_bins):
    """TE(X -> Y) at lag 1, histogram plug-in estimator.

    x_bins, y_bins: 1D int arrays of length T, values in [0, n_bins).
    TE = H(y_{t+1} | y_t) - H(y_{t+1} | y_t, x_t)
    """
    xt = x_bins[:-1]
    yt = y_bins[:-1]
    ytp1 = y_bins[1:]

    idx = (ytp1 * n_bins + yt) * n_bins + xt
    counts = np.bincount(idx, minlength=n_bins ** 3).astype(np.float64)
    counts = counts.reshape(n_bins, n_bins, n_bins)  # (ytp1, yt, xt)
    total = counts.sum()
    if total == 0:
        return 0.0
    p_xyz = counts / total

    p_yz = p_xyz.sum(axis=0)              # (yt, xt)
    p_yy = p_xyz.sum(axis=2)              # (ytp1, yt)
    p_y = p_yy.sum(axis=0)                # (yt,)

    nz = p_xyz > 0
    log_p_xyz = np.zeros_like(p_xyz)
    log_p_xyz[nz] = np.log(p_xyz[nz])

    log_p_yz = np.zeros_like(p_yz)
    log_p_yz[p_yz > 0] = np.log(p_yz[p_yz > 0])

    log_p_yy = np.zeros_like(p_yy)
    log_p_yy[p_yy > 0] = np.log(p_yy[p_yy > 0])

    log_p_y = np.zeros_like(p_y)
    log_p_y[p_y > 0] = np.log(p_y[p_y > 0])

    terms = (
        log_p_xyz
        - log_p_yz[None, :, :]
        - log_p_yy[:, :, None]
        + log_p_y[None, :, None]
    )
    return float(np.sum(p_xyz[nz] * terms[nz]))


def nodal_strength(matrix):
    """Per-row mean of a square matrix, excluding the diagonal (self) and NaNs.

    For a symmetric measure (FC, PLV) this is each node's average connectivity
    to every other node. For a directed one (dPLI, pTE; M[i, j] signed from i's
    point of view), it's each node's average net signed relationship to the rest
    -- e.g. for dPLI, positive means node i tends to lead the rest on average.
    """
    m = matrix.astype(np.float64).copy()
    np.fill_diagonal(m, np.nan)
    return np.nanmean(m, axis=1)


def percent_change(baseline, followup, eps=1e-3):
    """100 * (followup - baseline) / |baseline|, elementwise, NaN where
    |baseline| < eps.

    Percent change of an already-summarized scalar (e.g. nodal_strength output)
    -- NOT an average of per-connection percent changes, which is a different,
    less interpretable quantity since division doesn't commute with averaging.
    The eps guard exists because a measure whose baseline can sit at or near
    zero (dPLI is centered at 0 by construction; FC/PLV nodal strength can also
    be small) would otherwise produce huge or sign-meaningless percentages from
    dividing by a near-zero baseline.
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    followup = np.asarray(followup, dtype=np.float64)
    out = np.full(baseline.shape, np.nan)
    ok = np.abs(baseline) >= eps
    out[ok] = 100.0 * (followup[ok] - baseline[ok]) / np.abs(baseline[ok])
    return out


# Available for explicit opt-in only (see network_labels_gordon's merge_map
# argument) -- NOT applied by default. Gordon's original 13 network labels are
# kept as-is unless a caller explicitly passes this in.
#
# SMhand/SMmouth -> Somatomotor would be the one well-established
# simplification, if ever wanted: Gordon et al. 2016 (Cerebral Cortex
# 26(1):288) itself names these "Dorsal somatomotor" and "Ventral
# somatomotor" as two of its 10 classic, consistently-replicated networks,
# split purely by hand vs. mouth/face somatotopy.
#
# MedialParietal and ParietoOccip are the atlas's two genuinely atypical
# systems (the paper's own text puts them among "less well-known
# systems...identified only in more recent investigations", outside its list
# of 10 classic networks) but have no single, clearly-correct classic-network
# destination, so no merge is suggested for them here. Salience is small (4
# ROIs) but IS one of the 10 classic networks per the same source -- small
# parcel count alone doesn't mean atypical.
GORDON_SM_MERGE = {"SMhand": "Somatomotor", "SMmouth": "Somatomotor"}


def fisher_z_matrix(matrix, eps=1e-6):
    """Elementwise Fisher z-transform (arctanh) of a correlation matrix, with
    r clipped to [-1+eps, 1-eps] first so an r of exactly +-1 (e.g. the
    diagonal, or two near-duplicate ROI signals) doesn't produce +-inf. NaN
    entries (e.g. excluded ROIs) stay NaN.
    """
    r = np.clip(matrix.astype(np.float64), -1 + eps, 1 - eps)
    return np.arctanh(r)


def global_functional_connectivity(fc_matrix, eps=1e-6):
    """Global Functional Connectivity (GFC): each ROI's Fisher z-transformed
    Pearson correlation to every other ROI, averaged (self excluded).

    Definition follows Stoliker et al. 2026 (Nature, "Psychedelics align brain
    activity with context", s41586-026-10910-z) -- the primary analysis paper
    for this dataset (PsiConnect/hp008): "For each cortical vertex, Pearson's
    correlation to all other vertices...was computed, transformed to Fisher
    z-values and averaged." Unlike that paper, NOT restricted to same-
    hemisphere partners here -- averaged across the whole brain, matching
    this project's other nodal-strength summaries (nodal_strength()).

    This exists as a distinct, more stable alternative to nodal_strength(fc)
    specifically for percent-change reporting: nodal_strength(fc) averages
    raw signed Pearson r, which for some ROIs/networks nets to a value very
    close to zero purely from positive and negative connections cancelling
    out, making percent change explode. Fisher z-transforming each pairwise
    r before averaging doesn't prevent that near-zero-baseline behavior by
    itself near r=0 (z ~ r there) -- what actually stabilizes GFC in
    practice is that it is averaged over many partners (all other ROIs),
    which is far less likely to net out near zero than a coarse average over
    just a handful of network-level summary values (as nodal_strength of a
    network_summary matrix does). See compute_session_diff.py.
    """
    return nodal_strength(fisher_z_matrix(fc_matrix, eps=eps))


def network_labels_gordon(roi_names, combine_hemispheres=True, merge_map=None):
    """Parse Gordon ROI names ('L_Default_1', 'R_None_23', ...) into a network
    label per ROI: 'Default' if combine_hemispheres, else 'L_Default'/'R_Default'.

    Gordon's naming convention is exactly {L|R}_{Network}_{index} (no compound
    network names), unlike the 4S/Schaefer atlases (e.g. 'LH_Default_pCunPCC_1'),
    which is why this parser is Gordon-specific rather than fully generic.

    merge_map: optional {original_network_name: merged_name}, applied after
    parsing, to combine network labels (e.g. GORDON_SM_MERGE). None (default)
    applies no merge -- Gordon's original 13 network labels, unchanged.
    """
    if merge_map is None:
        merge_map = {}
    labels = []
    for name in roi_names:
        hemi, net = name.split("_")[0], name.split("_")[1]
        net = merge_map.get(net, net)
        labels.append(net if combine_hemispheres else f"{hemi}_{net}")
    return np.array(labels)


SCHAEFER_ATLAS_DIR = PROJECT_ROOT + "/hp008/sourcedata/atlases/tpl-fsLR"


def network_labels_schaefer(roi_names, atlas="4S156Parcels", combine_hemispheres=True):
    """Network label per ROI for a 4S/Schaefer atlas, read directly from the
    atlas's own dseg.tsv (authoritative, not re-derived by string-parsing the
    ROI name -- unlike Gordon, 4S atlases include non-cortical ROIs
    (subcortex/cerebellum) whose names don't follow the {hemi}_{net}_{idx}
    pattern at all, e.g. 'Cerebellar_Region1', so parsing would silently
    mislabel them).

    Cortical ROIs get their Yeo-7 'network_label' column value (Vis, SomMot,
    DorsAttn, SalVentAttn, Limbic, Cont, Default). Non-cortical ROIs have
    network_label == 'n/a' in the atlas file; those instead get their
    'atlas_name' column value (e.g. 'Cerebellum', 'ThalamusHCP',
    'SubcorticalHCP', 'CIT168Subcortical') as their group, so no ROI is
    dropped or mislabeled.

    combine_hemispheres: the dseg.tsv's network_label has no hemisphere in it
    already (e.g. 'Vis', not 'LH_Vis') -- combine_hemispheres=True uses it
    as-is; False prepends the hemisphere parsed from the ROI name's own
    prefix ('LH'/'RH', or the non-cortical ROI's own name if it has no such
    prefix, e.g. 'Cerebellar_Region1' has no hemisphere and is left ungrouped
    by hemisphere either way).
    """
    tsv_path = os.path.join(SCHAEFER_ATLAS_DIR,
                             f"tpl-fsLR_atlas-{atlas}_den-91k_dseg.tsv")
    # keep_default_na=False: the file's non-cortical rows use the literal
    # string "n/a" in network_label, which pandas would otherwise silently
    # convert to an actual NaN (it's in pandas' default NA-values list),
    # breaking the != "n/a" fallback check below.
    tsv = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
    net_col = tsv["network_label"].where(tsv["network_label"] != "n/a",
                                          tsv["atlas_name"])
    name_to_net = dict(zip(tsv["name"], net_col))

    labels = []
    for name in roi_names:
        net = name_to_net.get(name, "Unknown")
        if combine_hemispheres or "_" not in name:
            labels.append(net)
        else:
            hemi = name.split("_")[0]
            labels.append(f"{hemi}_{net}" if hemi in ("LH", "RH") else net)
    return np.array(labels)


def network_sort_order(roi_names, combine_hemispheres=True, networks=None):
    """Permutation that groups ROIs by network (alphabetically by network name,
    stable within each network -- same-network ROIs keep their original
    relative order), for reordering a full ROI x ROI matrix so that
    same-network ROIs sit next to each other.

    networks: precomputed (n_roi,) network labels (e.g. from
    network_labels_schaefer) to sort by; if None (default), derived from
    roi_names via network_labels_gordon, preserving prior behaviour.

    Returns (order, sorted_networks, boundaries):
      order: (n_roi,) indices such that roi_names[order] is network-grouped.
      sorted_networks: (n_roi,) network label per position, after reordering.
      boundaries: positions (0-indexed, into the reordered array) where one
        network's block ends and the next begins -- e.g. for drawing grid
        lines on a reordered matrix plot at boundary - 0.5.
    """
    if networks is None:
        networks = network_labels_gordon(roi_names, combine_hemispheres)
    order = np.argsort(networks, kind="stable")
    sorted_networks = networks[order]
    boundaries = np.where(sorted_networks[1:] != sorted_networks[:-1])[0] + 1
    return order, sorted_networks, boundaries


def network_summary(matrix, networks):
    """Collapse a full ROI x ROI matrix into a network x network summary, by
    averaging the already-computed ROI-pair connectivity values within each
    network x network block (not by averaging BOLD signal and recomputing --
    averaging raw signal across a network's ROIs before the Hilbert transform
    can blur or fabricate phase relationships no individual ROI actually has,
    which is especially distorting for PLV/dPLI/pTE).

    matrix: (n_roi, n_roi), may contain NaN (e.g. excluded/low-coverage ROIs --
        averaged with nanmean, so they simply don't contribute).
    networks: (n_roi,) network label per ROI (e.g. from network_labels_gordon).

    Works unchanged for both the symmetric measures (FC, PLV) and the directed,
    antisymmetric ones (dPLI, pTE): out[a, b] is the mean of matrix[i, j] over
    i in network a, j in network b. For directed matrices this preserves sign
    and direction (out[b, a] comes out as -out[a, b] automatically, since
    matrix[j, i] = -matrix[i, j] for every such pair); no special-casing needed.
    Self-pairs (i == j) are always excluded, which matters for the within-network
    diagonal entries (a == b) -- otherwise a small network's diagonal average
    would be dragged toward the self-comparison value (1 for FC/PLV, 0 for
    dPLI/pTE) rather than reflecting only genuine within-network ROI pairs.

    Returns (network_names, summary_matrix): network_names sorted, summary_matrix
    shape (n_networks, n_networks).
    """
    names = sorted(set(networks))
    n = len(names)
    idx_of = {net: np.where(networks == net)[0] for net in names}
    out = np.full((n, n), np.nan)
    for a, net_a in enumerate(names):
        ia = idx_of[net_a]
        for b, net_b in enumerate(names):
            ib = idx_of[net_b]
            block = matrix[np.ix_(ia, ib)]
            if net_a == net_b:
                mask = ~np.eye(len(ia), dtype=bool)
                vals = block[mask]
            else:
                vals = block.ravel()
            out[a, b] = np.nanmean(vals) if vals.size else np.nan
    return names, out


def pte_matrix(phase, n_bins=8):
    """Net pseudo transfer entropy, all directed pairs.

    P[i, j] = TE(i -> j) - TE(j -> i). Antisymmetric by construction.
    Expensive: O(n_parcels^2) transfer-entropy estimates, each O(T).
    """
    n = phase.shape[1]
    bins = _equipopulated_bins(phase, n_bins=n_bins)  # (T, n_parcels)
    te = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        xi = bins[:, i]
        for j in range(n):
            if i == j:
                continue
            te[i, j] = _transfer_entropy(xi, bins[:, j], n_bins)
    return te - te.T
