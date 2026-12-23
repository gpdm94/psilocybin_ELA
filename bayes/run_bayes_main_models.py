"""Fit the 24 main Bayesian models (8 units x 3 metrics) and write their summaries.

Units: the between-network model and the 7 Yeo networks. Metrics: number of distinct
states (negative binomial), transition rate and mean energy (Gaussian). See
bayes_models.py for the model specification.

Outputs, in --out-dir (default: elapy_output/bayes_final_schaefer300/):
  between_network/<metric>_trace.nc, within/<network>/<metric>_trace.nc
  between_network/between_network_summary.csv, within/sweep_summary.csv
A model whose trace already exists is summarized from disk, not refitted.

Usage:
  python run_bayes_main_models.py
  python run_bayes_main_models.py --units between_network --metrics transition_rate
"""
import argparse
import os

import arviz as az
import pandas as pd

import bayes_models as bm

LEAD = ["metric", "mu_beta_mean", "mu_beta_sd", "mu_beta_hdi_low", "mu_beta_hdi_high",
        "mu_beta_p_gt0", "mu_beta_pd", "hdi_excludes_0", "sigma_beta_median",
        "sigma_beta_hdi_high", "p_all_tasks_pos", "p_all_tasks_neg",
        "max_rhat", "min_ess_bulk", "min_ess_tail", "n_divergences"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=bm.BAYES_ROOT)
    ap.add_argument("--units", nargs="+", default=bm.UNITS, choices=bm.UNITS)
    ap.add_argument("--metrics", nargs="+", default=bm.METRICS, choices=bm.METRICS)
    a = ap.parse_args()

    within, between = [], []
    for unit in a.units:
        for metric in a.metrics:
            path = bm.trace_path(unit, metric, a.out_dir)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if os.path.exists(path):
                trace = az.from_netcdf(path)
                status = "cached"
            else:
                trace = bm.fit(bm.load_unit(unit, metric), metric)
                trace.to_netcdf(path)
                status = "fitted"
            row = bm.summarize_trace(trace)
            row["metric"] = metric
            print(f"{unit:16s} {metric:18s} {status}: mu_beta={row['mu_beta_mean']:.4g} "
                  f"[{row['mu_beta_hdi_low']:.4g}, {row['mu_beta_hdi_high']:.4g}] "
                  f"pd={row['mu_beta_pd']:.3f} divergences={row['n_divergences']}", flush=True)
            if unit == "between_network":
                between.append(row)
            else:
                row["network"] = unit
                within.append(row)

    beta_cols = lambda df: [c for c in df.columns if c.startswith("beta_")]
    if within:
        w = pd.DataFrame(within)
        w[["network"] + LEAD + beta_cols(w)].to_csv(
            os.path.join(a.out_dir, "within", "sweep_summary.csv"), index=False)
    if between:
        b = pd.DataFrame(between)
        b[LEAD + beta_cols(b)].to_csv(
            os.path.join(a.out_dir, "between_network", "between_network_summary.csv"), index=False)
    print(f"wrote summaries to {a.out_dir}")


if __name__ == "__main__":
    main()
