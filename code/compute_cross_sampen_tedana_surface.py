#!/usr/bin/env python3
"""Cross-sample entropy (CrEn) between all Schaefer-300 cortical ROIs, per subject and
session.

For each task and every paired subject, computes the 300x300 CrEn matrix of each session
from the cached ROI time series (cache_schaefer300_rest_scans.py), and saves it (raw/). Also
saves, per task, the group-average ses-02 - ses-01 matrix (ROIs ordered by Yeo-7 network)
and a cortical-surface map of each ROI's mean change.

Algorithm: identical to EntropyHub.XSampEn(m=2, r=0.2 * pooled SD), with EntropyHub's pooled
SD 0.2*sqrt((var1*(N-1) + var2*(N2-1)) / (N+N2-1)), verified against it to float precision.
It is reimplemented (recursive shift-and-AND over boolean match matrices, using the symmetry
of CrEn for equal-length signals) because it is about 15 times faster.

Options: --filt-lo/--filt-hi band-pass the time series first (zero-phase Butterworth,
phase_connectome.bandpass); --max-frames truncates each scan (duration-matched check).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from nilearn import plotting

import phase_connectome as pc
import surface_plot as sp
import tedana_surface as ts

CACHE_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/energy_landscape/_cache"
BASE_OUT_DIR = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/cross_sampen"
FINAL_PAIRED_SUBJECTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "final_paired_subjects.json")
with open(FINAL_PAIRED_SUBJECTS_PATH) as _f:
    FINAL_PAIRED_SUBJECTS = json.load(_f)
ATLAS = "4S356Parcels"
TASKS = ["rest", "meditation", "music", "movie"]
M = 2  # embedding dimension; r = 0.2 * pooled SD (EntropyHub default)
N_WORKERS = 8

# Yeo-7 canonical order, bilateral blocks (both hemispheres pooled per network)
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

# dataviz skill's validated diverging pair (blue<->red, neutral gray midpoint)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "psiconnect_diverging", ["#2a78d6", "#f0efec", "#e34948"], N=256)


def fast_xsampen_matrix(X):
    """X: (T, n_rois). Returns (n_rois, n_rois) cross-SampEn matrix (symmetric,
    diagonal NaN), fixed at embedding dimension m=2 (module constant `M`).
    Exact reimplementation of EntropyHub.XSampEn(m=2, r=None): B = count of
    length-2 matches, A = count of length-3 matches, XSampEn = -log(A/B).
    """
    T, n_rois = X.shape
    mat = np.full((n_rois, n_rois), np.nan)
    variances = X.var(axis=0)  # population variance (ddof=0), matches np.var default
    for i in range(n_rois):
        x = X[:, i]
        for j in range(i + 1, n_rois):
            y = X[:, j]
            r = 0.2 * np.sqrt((variances[i] * (T - 1) + variances[j] * (T - 1)) / (2 * T - 1))
            Mmat = np.abs(x[:, None] - y[None, :]) <= r          # length-1 matches
            C2 = Mmat[:-1, :-1] & Mmat[1:, 1:]                    # length-2 matches
            C3 = C2[:-1, :-1] & Mmat[2:, 2:]                      # length-3 matches
            B, A = C2.sum(), C3.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                val = -np.log(A / B)
            mat[i, j] = mat[j, i] = val
    return mat


def _worker(args):
    subject, x1, x2 = args
    t0 = time.time()
    mat1 = fast_xsampen_matrix(x1)
    mat2 = fast_xsampen_matrix(x2)
    dt = time.time() - t0
    return subject, mat1, mat2, dt


def paired_subjects(cache, task):
    """Subjects to use for `task`: final_paired_subjects.json is the single
    source of truth (not BOLD_EXCLUSIONS directly -- that dict can drift out
    of sync with the authoritative list, as happened with sub-PC230's music
    scan), intersected defensively with whichever subjects actually have
    both sessions cached."""
    keys = [k for k in cache.files if k != "roi_names"]
    ses1 = {k.split("_")[0] for k in keys if "_ses-01_" in k}
    ses2 = {k.split("_")[0] for k in keys if "_ses-02_" in k}
    paired = ses1 & ses2
    allowed = set(FINAL_PAIRED_SUBJECTS[task])
    return sorted(paired & allowed)


def plot_heatmap(matrix, roi_names, networks, task, n_subjects, out_path):
    order = sorted(range(len(roi_names)),
                    key=lambda idx: (NETWORK_ORDER.index(networks[idx]), idx))
    mat_ord = matrix[np.ix_(order, order)]
    nets_ord = [networks[i] for i in order]

    boundaries = [i for i in range(1, len(nets_ord)) if nets_ord[i] != nets_ord[i - 1]]
    block_starts = [0] + boundaries + [len(nets_ord)]
    block_centers = [(block_starts[k] + block_starts[k + 1]) / 2 - 0.5
                      for k in range(len(block_starts) - 1)]
    block_labels = [nets_ord[s] for s in block_starts[:-1]]

    vmax = float(np.nanmax(np.abs(mat_ord)))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat_ord, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#0b0b0b", lw=1.6)
        ax.axvline(b - 0.5, color="#0b0b0b", lw=1.6)
    ax.set_xticks(block_centers)
    ax.set_xticklabels(block_labels, rotation=45, ha="right", color="#52514e")
    ax.set_yticks(block_centers)
    ax.set_yticklabels(block_labels, color="#52514e")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("cross-SampEn (ses-02 - ses-01), group mean", color="#52514e")
    ax.set_title(f"task-{task}: cross-regional sample entropy, psilocybin - baseline\n"
                 f"Schaefer-300, n={n_subjects} paired subjects", color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    print(f"  saved matrix figure -> {out_path}", flush=True)


def plot_surface(roi_total_diff, task, out_path, atlas=ATLAS):
    vertex_vals = sp.roi_values_to_vertices(roi_total_diff, atlas)
    all_vals = np.concatenate([vertex_vals["L"][~np.isnan(vertex_vals["L"])],
                                vertex_vals["R"][~np.isnan(vertex_vals["R"])]])
    vmax = float(np.nanmax(np.abs(all_vals))) if all_vals.size else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), subplot_kw={"projection": "3d"})
    for col, hemi in enumerate(["L", "R"]):
        mesh = sp.surf_mesh_path(hemi)
        plotting.plot_surf_stat_map(
            mesh, vertex_vals[hemi], hemi="left" if hemi == "L" else "right",
            view="lateral", cmap=DIVERGING_CMAP, vmax=vmax, colorbar=(col == 1),
            title=f"{hemi} hemisphere",
            axes=axes[col], figure=fig,
        )
    fig.suptitle(f"task-{task}: total cross-SampEn change per ROI (psilocybin - baseline)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    print(f"  saved surface figure -> {out_path}", flush=True)


def run_task(task, pool, out_dir, raw_dir, filt_band, max_frames=None):
    t_task0 = time.time()
    print(f"\n=== task-{task} ===", flush=True)
    cache_path = os.path.join(CACHE_DIR, f"{ATLAS}_{task}_scans.npz")
    cache = np.load(cache_path, allow_pickle=True)
    roi_names = list(cache["roi_names"])
    networks = list(pc.network_labels_schaefer(np.array(roi_names), atlas=ATLAS,
                                                combine_hemispheres=True))

    subjects = paired_subjects(cache, task)
    print(f"  {len(subjects)} paired subjects (ses-01 & ses-02, per final_paired_subjects.json)", flush=True)

    os.makedirs(raw_dir, exist_ok=True)

    cached, to_compute = [], []
    for s in subjects:
        raw_path = os.path.join(raw_dir, f"{s}_task-{task}_cross_sampen.npz")
        (cached if os.path.exists(raw_path) else to_compute).append(s)
    print(f"  {len(cached)} already cached in raw/ (skipping entropy recomputation), "
          f"{len(to_compute)} to compute", flush=True)

    subject_to_diff = {}
    done = 0
    for subject in cached:
        raw_path = os.path.join(raw_dir, f"{subject}_task-{task}_cross_sampen.npz")
        d = np.load(raw_path, allow_pickle=True)
        subject_to_diff[subject] = d["ses02"] - d["ses01"]
        done += 1
        print(f"  [{done}/{len(subjects)}] {subject} loaded from cache", flush=True)

    def _session_array(subject, session):
        x = cache[f"{subject}_{session}_task-{task}"]
        if max_frames is not None:
            x = x[:max_frames]  # duration-matched sensitivity analysis
        if filt_band is not None:
            lo, hi = filt_band
            x = pc.bandpass(x, tr=ts.TR, lo=lo, hi=hi)
        return x

    jobs = [(s, _session_array(s, "ses-01"), _session_array(s, "ses-02")) for s in to_compute]
    for subject, mat1, mat2, dt in pool.imap_unordered(_worker, jobs):
        subject_to_diff[subject] = mat2 - mat1
        np.savez_compressed(os.path.join(raw_dir, f"{subject}_task-{task}_cross_sampen.npz"),
                             ses01=mat1, ses02=mat2, roi_names=roi_names)
        done += 1
        print(f"  [{done}/{len(subjects)}] {subject} done ({dt:.1f}s)", flush=True)

    # Stack in `subjects`' own order (not completion order) so per_subject_diff
    # rows align exactly with the saved `subjects` list, row for row.
    diffs = np.stack([subject_to_diff[s] for s in subjects], axis=0)
    group_mean_diff = np.nanmean(diffs, axis=0)

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"task-{task}_group_diff_cross_sampen.npz")
    np.savez_compressed(npz_path, group_mean_diff=group_mean_diff, roi_names=roi_names,
                         networks=networks, subjects=subjects, per_subject_diff=diffs)
    print(f"  saved group-diff data -> {npz_path}", flush=True)

    heatmap_path = os.path.join(out_dir, f"task-{task}_cross_sampen_matrix_diff.png")
    plot_heatmap(group_mean_diff, roi_names, networks, task, len(subjects), heatmap_path)

    roi_total_diff = {name: float(np.nanmean(np.delete(group_mean_diff[idx], idx)))
                       for idx, name in enumerate(roi_names)}
    surface_path = os.path.join(out_dir, f"task-{task}_cross_sampen_surface_diff.png")
    try:
        plot_surface(roi_total_diff, task, surface_path)
    except ValueError as err:  # surface mesh not available on this mount: skip the figure only
        print(f"  surface figure skipped ({err})", flush=True)

    print(f"  task-{task} done in {(time.time()-t_task0)/60:.1f} min", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filt-lo", type=float, default=None,
                     help="Bandpass low cutoff in Hz (requires --filt-hi). Omit both for "
                          "unfiltered (default, matches the original/main-results pipeline).")
    ap.add_argument("--filt-hi", type=float, default=None,
                     help="Bandpass high cutoff in Hz (requires --filt-lo).")
    ap.add_argument("--max-frames", type=int, default=None,
                     help="Truncate every scan to its first N frames before entropy (duration-matched "
                          "analysis; 367 = movie length). Writes to its own cross_sampen[_filt...]_dm<N> dir.")
    args = ap.parse_args()
    if (args.filt_lo is None) != (args.filt_hi is None):
        ap.error("--filt-lo and --filt-hi must be given together")
    return args


def main():
    args = parse_args()
    if args.filt_lo is None:
        filt_band = None
        out_dir = BASE_OUT_DIR
    else:
        filt_band = (args.filt_lo, args.filt_hi)
        suffix = f"filt_{args.filt_lo:g}_{args.filt_hi:g}Hz".replace(".", "")
        out_dir = f"{BASE_OUT_DIR}_{suffix}"
    if args.max_frames is not None:
        out_dir = f"{out_dir}_dm{args.max_frames}"
    raw_dir = os.path.join(out_dir, "raw")

    os.makedirs(out_dir, exist_ok=True)
    print(f"Output folder: {out_dir}", flush=True)
    if filt_band is not None:
        print(f"Bandpass filter: {filt_band[0]}-{filt_band[1]} Hz (TR={ts.TR}s, zero-phase Butterworth)",
              flush=True)
    with Pool(N_WORKERS) as pool:
        for task in TASKS:
            run_task(task, pool, out_dir, raw_dir, filt_band, args.max_frames)
    print("\nAll tasks done.", flush=True)


if __name__ == "__main__":
    main()
