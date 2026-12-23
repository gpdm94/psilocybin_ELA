# Maximum entropy models (MEM)

The code that applies elapy (MEM / energy landscape) to PsiConnect. Model fitting itself is
done by elapy. This folder holds what is
specific to this study: data preparation, node and model definitions, group (archetype) fits,
per-scan metrics and paired statistics.

## External code (not included)
- elapy: https://github.com/okumakito/elapy. Set `ELAPY_PATH` to your clone.

## Input
Parcellated, dummy-trimmed BOLD time series, one file per task:

`<PSICONNECT_ROOT>/results_phase_connectome/tedana_surface/energy_landscape/_cache/4S356Parcels_<task>_scans.npz`

- `roi_names`: the 300 Schaefer cortical ROI names (`LH_Vis_1`, ...), in the atlas's order.
- One array of shape (T, 300) per scan, keyed `sub-PCxxx_ses-0y_task-<task>`.

The atlas table and label file are also read, to assign ROIs to Yeo networks and to count
vertices per ROI: `hp008/sourcedata/atlases/tpl-fsLR/tpl-fsLR_atlas-4S356Parcels_den-91k_dseg.{tsv,dlabel.nii}`.
`final_paired_subjects.json` lists the participants included per task.

## Files

| File | What it does |
|---|---|
| `mem_elapy_modifications.py` | Our changes to elapy, after Theis et al.: two-stage maximum-likelihood fit (pseudolikelihood warm start, then L-BFGS-B), basins labelled by their minimum state, and a corrected disconnectivity-graph computation. |
| `mem_model_fitting_and_metrics.py` | Shared MEM functions: z-scoring and binarization, top/bottom-switching node selection, pooling all scans into one group model, per-scan metrics (distinct states, transition rate, energy), and paired Wilcoxon tests with BH-FDR. |
| `mem_random_subset_draws.py` | One random 10-ROI draw: fit, per-scan metrics and paired tests. Also loops over draws and summarizes them. |
| `mem_schaefer300_data.py` | Loads the time series and the Schaefer-300 network labels. |
| `atlas_vertex_counts.py` | Vertex count per ROI, used to weight ROIs when averaging into network signals for the between-network model. |
| `run_mem_between_network.py` | **Run:** between-network model (7 Yeo networks as nodes), all tasks. |
| `run_mem_within_network_topbottom.py` | **Run:** within-network models of the 10 highest- and 10 lowest-switching ROIs per network, using one ranking shared across tasks. |
| `run_mem_within_network_random_subsets.py` | **Run:** 500 random 10-ROI subsets per network and task. |
| `mem_between_network_extreme_states.py` | **Run** (after the between-network model): time spent in the all-on and all-off states of the between-network landscape and their share of the mean-energy change. |
| `mem_between_network_basin_metrics.py` | **Run** (Table S10): basins and local minima of the between-network landscape, and per-scan basin occupancy, time at the minima and dwell time, with paired Wilcoxon tests (printed). |
| `config.py` | Paths (`PSICONNECT_ROOT`, `ELAPY_PATH`). |

## Run order
```bash
python run_mem_between_network.py
python run_mem_within_network_topbottom.py
python run_mem_within_network_random_subsets.py
python mem_between_network_extreme_states.py
python mem_between_network_basin_metrics.py
```
Outputs go to `results_phase_connectome/tedana_surface/energy_landscape/elapy_output/<task>_schaefer300/`:
`between_network/`, `<network>_top/`, `<network>_bottom/`, `top_bottom_paired_stats.csv` and
`permutations/`. These are the folders the downstream statistics and figures read.

## Differences from the scripts used during the analysis
These files are copies of the project scripts, renamed:

| New name | Original name |
|---|---|
| `mem_elapy_modifications.py` | `elapy_theis.py` |
| `mem_model_fitting_and_metrics.py` | `run_elapy_theis_rest.py` |
| `mem_random_subset_draws.py` | `run_elapy_theis_permutations.py` |
| `mem_schaefer300_data.py` | `run_schaefer300_permutations.py` |
| `run_mem_between_network.py` | `run_schaefer300_fixed_models_paired_only.py` |
| `run_mem_within_network_topbottom.py` | `run_schaefer300_topbottom_crosstask_paired_only.py` |
| `run_mem_within_network_random_subsets.py` | `run_schaefer300_permutations_paired_only.py` |
| `mem_between_network_extreme_states.py` | `between_network_extreme_states.py` |
| `mem_between_network_basin_metrics.py` | `between_network_basin_metrics.py` |

Only these changes were made:
- Imports and mentions updated to the new names. Hard-coded paths moved to `config.py`.
- Output names: the analysis versions wrote to folders and files with a `_paired_only` or
  `_crosstask_paired_only` suffix, which were then renamed by hand. These scripts write the
  final names directly. `run_mem_between_network.py` no longer writes a combined statistics
  file (it fits one model, so the file only repeated `between_network/paired_stats.csv`).
  Checked with a dry run (fitting skipped): the folder and file names, and the model order of
  `top_bottom_paired_stats.csv`, match the results used for the paper.
- Module headers and comments rewritten to describe the code, without the editing history.
- Removed the old entry points (`main()`) of the three shared modules. They ran an earlier
  Glasser-atlas pilot that is not part of the paper, along with the function that parcellated
  the surface data directly.
- `run_mem_between_network.py` now fits only the between-network model. The original also
  refit the top/bottom models with a per-task ranking, which the paper does not use.
- The vertex-count functions are copied unchanged into `atlas_vertex_counts.py`.
- The two between-network state scripts import from the modules above instead of the old
  ones. They loaded the scans through a duration-matching helper with no truncation
  (`truncated_scans(task, 10**6)`); this is now `paired_scans(task)`, the same paired-subject
  scans at full length.

Check performed on the rest data (118 scans): vertex counts, node lists of all 15 models, the
pooled between-network data and its fitted parameters (h, J) are identical to the original
scripts. The settings of the run scripts are also identical. The two between-network state
scripts reproduce their saved outputs (`per_scan.csv`, `summary.csv`,
`basin_metrics_per_scan.csv`) exactly, and print identical test results.

## Ising temperature
Ising temperature was computed with the code of Ruffini et al.
(https://github.com/giulioruffini/LSD-paper-code-Ruffini-et-al.-2022, classes `Itailor` and `Inet`),
which is cited, not redistributed. The repository has no licence.
The input was the same per-scan z-scored and binarized data as the MEM (+1 when z > 0,
otherwise −1; `zscore_binarize` in `mem_model_fitting_and_metrics.py`). Settings:
- Archetype: fit once per task and region set (whole brain, 300 ROIs; each of the 7 networks)
  on the pooled scans of all paired participants, both sessions. Step size `delta_t = 0.05`,
  at most 8000 iterations, tolerance `1e-9`.
- Personalization: β of each scan by grid search over 0.01 to 9.99 in steps of 0.01, with the
  archetype fixed. Temperature = 1/β.
- Paired Wilcoxon test, psilocybin vs baseline; BH-FDR across the 7 networks within each task;
  whole brain uncorrected.

Expected output layout (read by `../figure_statistics/` and `../code/`), under
`results_phase_connectome/tedana_surface/energy_landscape/elapy_output/`: one CSV per task and
region set, named `personalized_ising_temperature_ruffini_code.csv`, with at least the columns
`subject`, `session` (`ses-01`/`ses-02`) and `temperature`:
- `<task>_schaefer300_full/` (whole brain, 300 ROIs)
- `<task>_schaefer300_wholenetwork/<network>/` (each Yeo-7 network)
- `<task>_aal90_mean/`, `<task>_aal90_median/` (AAL-90 whole-brain comparison; binarized at
  the mean, as in the main analysis, or at the median)
