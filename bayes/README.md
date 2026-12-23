# Bayesian hierarchical models of the psilocybin effect on MEM metrics

These scripts fit the Bayesian models reported in the manuscript, using the MEM metrics
produced by the scripts in `../mem_ising/`. The models are implemented in PyMC; the
specification, priors and summaries are specific to this study.

## Requirements

PyMC 5.6.1, ArviZ 0.15.1, NumPy, pandas (Python 3.11). Results in the manuscript were
obtained with these versions; other versions may give slightly different draws.

Reproducibility check (2026-12-16): refitting with this code reproduces the saved
transition-rate and mean-energy posteriors bit for bit. The distinct-states posteriors
were fitted in October 2026 in an earlier environment (same PyMC version, different
numerical libraries), so a refit gives different draws with the same conclusions (e.g.
between-network mu_beta 0.0030 [-0.047, 0.049] saved vs 0.0034 [-0.040, 0.052] refit).

Set the data location as for the other folders (see `config.py`):
`PSICONNECT_ROOT` = the directory containing `results_phase_connectome/`.

## Inputs

From the MEM pipeline, under
`results_phase_connectome/tedana_surface/energy_landscape/elapy_output/`:

- `<task>_schaefer300/permutations/<network>_per_subject_values.csv`
  within-network metrics per subject, session and random 10-ROI subset (500 subsets);
  the models use the average over subsets.
- `<task>_schaefer300/between_network/dynamics.csv`
  between-network metrics per subject and session.

Only subjects with both sessions in a task are used (paired subjects).

## Files

| File | What it does | Manuscript |
|---|---|---|
| `bayes_models.py` | Data loaders, the two model definitions (negative binomial for distinct states; Gaussian with baseline-SD-scaled priors for transition rate and mean energy), summary (posterior mean, 95% HDI, probability of direction, probability that all four task effects share a sign, diagnostics) | Methods |
| `run_bayes_main_models.py` | Fits the 24 main models (between-network + 7 networks, x 3 metrics) and writes traces and summary tables | Fig. 4, Fig. S14, Tables S5-S6 |
| `bayes_posterior_predictive_checks.py` | Posterior predictive p-values for session means/SDs and for the within-subject change | Table S7 |
| `bayes_joint_network_model.py` | Joint model across the 7 networks, and pairwise contrasts between network effects | Fig. S15, Tables S8-S9 |
| `config.py` | Data paths (environment variables) | |

## Run order

```bash
python run_bayes_main_models.py
python bayes_posterior_predictive_checks.py
python bayes_joint_network_model.py --metric n_distinct_states
python bayes_joint_network_model.py --metric transition_rate
python bayes_joint_network_model.py --metric energy_trace_mean
python bayes_joint_network_model.py --summarize
```

Fits are cached: a model whose trace file exists is read, not refitted. Each main model
takes minutes; each joint model takes hours.

## Outputs

Under `elapy_output/bayes_final_schaefer300/`:
- `between_network/<metric>_trace.nc`, `within/<network>/<metric>_trace.nc`
- `between_network/between_network_summary.csv`, `within/sweep_summary.csv`
- `posterior_predictive_checks/ppc_pvalues.csv`, `ppc_summary.csv`

Under `elapy_output/bayes_joint_network_schaefer300/`:
- `<metric>_trace.nc`, `<metric>_network_scale.csv`
- `joint_network_effects.csv`, `joint_network_contrasts.csv`

## Relation to the analysis scripts used during the project

This folder replaces these scripts in `../code/`, which built the final results in
several rounds:

| Original | Now |
|---|---|
| `bayes_sweep_networks_metrics.py` (count model) | `bayes_models.build_count_model` |
| `bayes_prior_sensitivity_schaefer300.py`, condition `baseline_sd` (Gaussian model, summary) | `bayes_models.build_gaussian_model`, `summarize_trace` |
| `bayes_sweep_schaefer300.py`, `bayes_between_network_schaefer300.py` (loaders) | `bayes_models.load_within`, `load_between` |
| `bayes_assemble_final_schaefer300.py` (collecting the final traces) | `run_bayes_main_models.py` fits directly into the final layout |
| `bayes_task_consistency_rope.py` (probability all tasks share a sign) | `bayes_models.summarize_trace` (`p_all_tasks_pos`, `p_all_tasks_neg`) |
| `bayes_count_likelihood_check.py`, `bayes_gaussian_ppc.py` | `bayes_posterior_predictive_checks.py` |
| `bayes_joint_network_model.py`, `bayes_joint_network_contrasts.py` | `bayes_joint_network_model.py` |

Not included, because not reported in the manuscript: alternative prior widths for
sigma_beta, the log-normal likelihood comparison, the ROPE analysis of task differences,
the extended model with task-specific variances, and plotting code. The duration-matched
refit (Fig. S13, Table S4D) is also left out by choice; its script is
`../code/bayes_duration_matched.py`.
