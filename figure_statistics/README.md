# Group statistics and figures for Ising temperature and MEM

These scripts compute the frequentist group statistics reported for the Ising temperature
and the MEM models, and draw the figures that show them. They read only the outputs of
the MEM pipeline (`../mem_ising/`) and the per-subject Ising temperatures, and need no
other module of this repository besides `common.py` and `config.py`.

Requirements: Python 3, NumPy, pandas, SciPy, matplotlib, seaborn.
Set `PSICONNECT_ROOT` as for the other folders (see `config.py`).

## Files

| File | What it does | Manuscript |
|---|---|---|
| `ising_temperature_group_stats.py` | Psilocybin vs baseline Ising temperature (whole brain and 7 networks): Wilcoxon signed-rank, paired t-test, percentage change, BH-FDR | Fig. 1, Fig. S1 |
| `mem_topbottom_pooled_fdr.py` | BH-FDR for the top-/bottom-switching MEM models (family of 6 per task and network: 3 metrics x top/bottom); box plots for these and for the between-network model | Fig. 2, Figs. S6-S8 |
| `ising_temperature_vs_mem_correlations.py` | Spearman correlation between the change in Ising temperature and the change in each MEM metric, BH-FDR per task | Fig. S12 (within networks), Fig. S2 (between networks) |
| `common.py` | Paths, labels, plot style, BH-FDR, significance stars | |

## Inputs

All under `results_phase_connectome/tedana_surface/energy_landscape/elapy_output/`.

Ising temperature (estimated with the code of Ruffini et al., 2022; see `../mem_ising/README.md`),
one CSV per task and node set with columns `subject`, `session` (`ses-01`/`ses-02`), `temperature`:
- `<task>_schaefer300_full/personalized_ising_temperature_ruffini_code.csv` (whole brain, 300 ROIs)
- `<task>_schaefer300_wholenetwork/<network>/personalized_ising_temperature_ruffini_code.csv`

MEM (from `../mem_ising/`), per task in `<task>_schaefer300/`:
- `<network>_top/`, `<network>_bottom/`, `between_network/`: `dynamics.csv`, `paired_stats.csv`
- `permutations/<network>_per_subject_values.csv`

## Outputs

In the same directory:
- `ising_temperature_group_stats.csv`, `ising_temperature_ruffini_style_figures/`
- `topbottom_switching_figures_pooled6_fdr/` (q-values CSV and figures)
- `ising_temperature_vs_mem_metrics_correlations_paired_main3.csv`,
  `ising_temperature_vs_mem_between_network_correlations.csv` and their figures

## Verification (2026-12-16)

Run on a copy of the project results, these scripts reproduce the statistics of the
scripts used for the manuscript (differences only at floating-point rounding; one
Wilcoxon p-value of order 1e-7 differs in the fifth significant digit), and all nine
figures are pixel-identical to the original scripts' output in the same environment.

## Relation to the analysis scripts used during the project

| Original (in `../code/`) | Now |
|---|---|
| `plot_ruffini_style_temperature_figures.py` (FDR and Figs. 1, S1), with the paired tests from `run_ising_temperature_paired_only.py` | `ising_temperature_group_stats.py` |
| `plot_topbottom_switching_boxplots_pooled6_fdr.py` (+ helpers from 4 other modules) | `mem_topbottom_pooled_fdr.py` |
| `plot_ising_temperature_mem_correlation.py`, `plot_ising_temperature_mem_between_network.py` | `ising_temperature_vs_mem_correlations.py` |

Changes:
- The Ising statistics are computed from the per-subject temperatures, so the summary
  files written by the temperature-estimation wrapper are no longer needed. The FDR
  results go to a new file; no input is overwritten.
- The pooled-6 q-values, previously shown only as stars on the figures, are saved to
  `topbottom_pooled6_fdr_qvalues.csv`.
- Only the figures used in the manuscript are drawn.
- The original box-plot script imported elapy indirectly, and elapy sets seaborn's
  "talk" plotting context (font scale 0.8) on import; the published Figs. 2 and S6-S8
  were drawn with it. `mem_topbottom_pooled_fdr.py` sets the same context explicitly.
