#!/usr/bin/env python3
"""ROI x ROI connectomes of the tedana-GLM surface data (FC/PLV/dPLI/pTE; not part of
the manuscript).

Used here only for discover_subjects(), which lists the subjects of the tedana-GLM
derivatives folder (imported by cache_schaefer300_rest_scans.py).
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import argparse
import csv
import glob
import multiprocessing
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_connectome as pc
import tedana_surface as ts

OUT = PROJECT_ROOT + "/results_phase_connectome/tedana_surface/raw_connectomes"

SESSIONS = ["ses-01", "ses-02"]
TASKS = ["rest", "meditation", "music", "movie"]
ATLASES = [f"4S{i}Parcels" for i in range(156, 1057, 100)] + ["Glasser", "Gordon"]


def discover_subjects(base=ts.TEDANA_BASE):
    return sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(f"{base}/sub-PC*/"))


def one_scan(subject, session, task, atlas, include_pte, out_dir, pte_only=False):
    """pte_only: skip recomputing FC/PLV/dPLI and reuse them byte-for-byte
    from this scan's existing output file (falls back to a full computation
    if no existing file is found) -- for adding pTE to already-computed
    connectomes without redoing the other three measures. Note: FC/PLV/dPLI
    together are a small fraction of one_scan's total runtime compared to
    pTE's O(n_parcels^2) loop (measured ~0.36s vs ~13s for a 300-ROI scan),
    so this doesn't meaningfully speed up a from-scratch run -- it's about
    not doing needless work / any risk of the reused values silently
    diverging from what's already on disk, not about wall-clock time."""
    out_name = f"{subject}_{session}_task-{task}_atlas-{atlas}.npz"
    out_path = os.path.join(out_dir, out_name)
    existing = None
    if pte_only and os.path.exists(out_path):
        existing = np.load(out_path)

    surf_data = ts.load_surface_bold(subject, session, task)
    roi_names, x = ts.parcellate(surf_data, atlas)  # (T, n_parcels), unfiltered

    # Gordon: fixed drop-list (phase_connectome.GORDON_DROP_ROIS), same as
    # run_hp008_connectome.py, applied uniformly before any NaN check.
    if atlas == "Gordon":
        keep = ~np.isin(roi_names, pc.GORDON_DROP_ROIS)
        roi_names = roi_names[keep]
        x = x[:, keep]

    n = len(roi_names)

    # Per-scan data-driven NaN exclusion (e.g. a parcel with zero-coverage
    # vertices in this subject), mirroring run_hp008_connectome.py.
    valid = ~np.isnan(x).any(axis=0)
    if atlas == "Gordon" and not valid.all():
        unexpected = list(roi_names[~valid])
        raise ValueError(
            f"{subject} {session} {task}: unexpected NaN ROI(s) in Gordon "
            f"after the fixed GORDON_DROP_ROIS drop: {unexpected} -- "
            "GORDON_DROP_ROIS needs updating"
        )
    n_excluded = int((~valid).sum())
    excluded_rois = ";".join(roi_names[~valid])
    if valid.sum() < 2:
        raise ValueError(f"only {int(valid.sum())} usable (non-NaN) ROIs out of {n}")

    xv = x[:, valid]
    xb = pc.bandpass(xv, tr=ts.TR)
    phase = pc.analytic_phase(xb)
    n_valid = int(valid.sum())
    idx = np.where(valid)[0]

    if existing is not None and np.array_equal(existing["roi_names"], roi_names) \
            and np.array_equal(existing["valid_roi"], valid):
        # Reuse FC/PLV/dPLI byte-for-byte -- only pTE needs to be (re)computed.
        fc, plv, dpli = existing["fc"], existing["plv"], existing["dpli"]
    else:
        if existing is not None:
            print(f"  {out_name}: existing file's roi_names/valid_roi don't match "
                  "this run -- recomputing FC/PLV/dPLI too instead of reusing")
        fc = np.full((n, n), np.nan)
        plv = np.full((n, n), np.nan)
        dpli = np.full((n, n), np.nan)
        fc_v = pc.fc_matrix(xb)
        plv_v = pc.plv_matrix(phase)
        dpli_v = pc.dpli_matrix(phase)
        fc[np.ix_(idx, idx)] = fc_v
        plv[np.ix_(idx, idx)] = plv_v
        dpli[np.ix_(idx, idx)] = dpli_v

    pte = np.full((n, n), np.nan)
    # pte_matrix is a naive O(n_parcels^2) pairwise loop -- excluded by
    # default until vectorized, same as run_hp008_connectome.py.
    pte_v = pc.pte_matrix(phase) if include_pte else np.full((n_valid, n_valid), np.nan)
    pte[np.ix_(idx, idx)] = pte_v

    iu = np.triu_indices(n_valid, k=1)
    plv_fc_r = float(np.corrcoef(plv[np.ix_(idx, idx)][iu], fc[np.ix_(idx, idx)][iu])[0, 1])

    np.savez_compressed(
        out_path, fc=fc, plv=plv, dpli=dpli, pte=pte, roi_names=roi_names,
        valid_roi=valid,
    )

    return dict(
        subject=subject,
        session=session,
        task=task,
        atlas=atlas,
        n_parcels=n,
        n_frames=x.shape[0],
        output=out_path,
        plv_fc_corr=plv_fc_r,
        pte_included=include_pte,
        n_excluded_rois=n_excluded,
        excluded_rois=excluded_rois,
    )


def process_subject_session(job):
    """Runs all (task, atlas) combos for one (subject, session). Top-level
    function (not a closure) so it's picklable for multiprocessing."""
    subject, session, tasks, atlases, include_pte, out_dir, pte_only = job
    rows = []
    for task in tasks:
        for atlas in atlases:
            try:
                row = one_scan(subject, session, task, atlas, include_pte, out_dir,
                                pte_only=pte_only)
                row["status"] = "ok"
            except Exception as e:
                row = dict(subject=subject, session=session, task=task,
                           atlas=atlas, status=f"FAILED: {e}")
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=None,
                     help="Default: all sub-PC* dirs found under tedana-0.0.12-GLM at run time.")
    ap.add_argument("--sessions", nargs="+", default=SESSIONS)
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--atlases", nargs="+", default=ATLASES)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--include-pte", action="store_true",
                     help="Compute pTE too (slow: naive O(n_parcels^2) pairwise "
                          "loop, not yet vectorized). Excluded by default.")
    ap.add_argument("--pte-only", action="store_true",
                     help="Reuse FC/PLV/dPLI byte-for-byte from each scan's existing "
                          "output file instead of recomputing them (falls back to a "
                          "full computation if no existing file is found). Implies "
                          "--include-pte. Use when adding pTE to already-computed "
                          "connectomes without redoing the other three measures.")
    ap.add_argument("--workers", type=int, default=6,
                     help="Parallel worker processes, one per (subject, session). "
                          "Set to 1 for serial execution.")
    args = ap.parse_args()
    if args.pte_only:
        args.include_pte = True

    subjects = args.subjects if args.subjects is not None else discover_subjects()
    os.makedirs(args.out, exist_ok=True)

    jobs = [(subject, session, args.tasks, args.atlases, args.include_pte, args.out,
              args.pte_only)
            for subject in subjects for session in args.sessions]

    n_total = len(jobs) * len(args.tasks) * len(args.atlases)
    print(f"{len(subjects)} subjects x {len(args.sessions)} sessions x "
          f"{len(args.tasks)} tasks x {len(args.atlases)} atlases = {n_total} scans, "
          f"{args.workers} worker(s)")

    all_rows = []
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            n_done_jobs = 0
            for rows in pool.imap(process_subject_session, jobs):
                all_rows.extend(rows)
                n_done_jobs += 1
                n_ok = sum(1 for r in rows if r.get("status") == "ok")
                print(f"[{n_done_jobs}/{len(jobs)} sub-session jobs] "
                      f"{rows[0]['subject']} {rows[0]['session']}: "
                      f"{n_ok}/{len(rows)} ok")
    else:
        for n_done_jobs, job in enumerate(jobs, start=1):
            rows = process_subject_session(job)
            all_rows.extend(rows)
            n_ok = sum(1 for r in rows if r.get("status") == "ok")
            print(f"[{n_done_jobs}/{len(jobs)} sub-session jobs] "
                  f"{rows[0]['subject']} {rows[0]['session']}: {n_ok}/{len(rows)} ok")

    # Deterministic order regardless of parallel completion order.
    order = {v: i for i, v in enumerate(subjects)}
    task_order = {v: i for i, v in enumerate(args.tasks)}
    atlas_order = {v: i for i, v in enumerate(args.atlases)}
    session_order = {v: i for i, v in enumerate(args.sessions)}
    all_rows.sort(key=lambda r: (order[r["subject"]], session_order[r["session"]],
                                  task_order[r["task"]], atlas_order[r["atlas"]]))

    manifest_path = os.path.join(args.out, "manifest.csv")
    fieldnames = ["subject", "session", "task", "atlas", "n_parcels", "n_frames",
                  "output", "plv_fc_corr", "pte_included", "n_excluded_rois",
                  "excluded_rois", "status"]
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    n_failed = sum(1 for r in all_rows if r.get("status") != "ok")
    print(f"\n{len(all_rows)} scans processed, {n_failed} failed. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
