# code/

Parcellated time series, cross-regional sample entropy (CrEn) and the Ising temperature
analyses of behaviour. See `../README.md` for setup, run order and the figure → statistics map.
Run scripts from this folder.

## 1. Parcellated time series
- `cache_schaefer300_rest_scans.py --task {rest,meditation,music,movie}`: loads the
  tedana-GLM fsLR32k surface data, drops the 5 zero-valued dummy frames and averages it into
  Schaefer-300 ROIs (cache read by `../mem_ising/`).
  Helper modules: `tedana_surface.py`, `phase_connectome.py`, `surface_plot.py`,
  `run_tedana_surface_connectome.py`.

## 2. Cross-regional sample entropy (CrEn)
- `compute_cross_sampen_tedana_surface.py`: 300×300 CrEn per subject and session
  (m = 2, r = 0.2 × pooled SD; an exact reimplementation of `EntropyHub.XSampEn`).
  Band-pass variants: `--filt-lo 0.008 --filt-hi 0.09` and `--filt-lo 0.03 --filt-hi 0.07`.
- `compute_cross_sampen_network_stats.py [--cross-sampen-dir DIR]`: within- and
  between-network Wilcoxon tests, BH-FDR per task (Figure 5A, Figure S16).
- `correlate_cross_sampen_ising_temperature.py`, `correlate_cross_sampen_mem_schaefer300.py`,
  `correlate_cross_sampen_mem_between_network.py`: CrEn vs Ising temperature and vs MEM metrics
  (Figure 5B-C, Figures S17-S19).

## 3. Ego-dissolution (EDI)
- `mixedmodel_ising_temperature_edi.py`: mixed model of the Ising temperature change vs
  EDI_ONE (rated right after the scan), pooled over tasks (Figure 6).
- `mixedmodel_mem_crossampen_edi.py`: the same model for CrEn and the MEM metrics.
- To use EDI_TWO (rated at the end of the session) instead, set `PREDICTOR = "EDI_TWO"` in
  `mixedmodel_ising_temperature_edi.py`; the other EDI scripts, including the AAL-90
  comparison, follow it.
- `compare_ising_temperature_aal90.py`: AAL-90 whole-brain temperature compared with the
  Schaefer-300 result (input layout in `../mem_ising/README.md`).

## Other
- `plot_style.py`: plot style constants and drawing helpers shared by the figure-producing
  scripts here (copied unchanged from the original plotting scripts).
- `final_paired_subjects.json`, `config.py`.
