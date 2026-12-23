"""Posterior predictive checks of the 24 main Bayesian models (Table S7).

For each model, data are replicated from the posterior (same model, saved trace; no
refit). For each task, six statistics of the observed data are compared with their
replicated distribution: the mean and SD of each session, and the mean and SD of the
within-subject change (psilocybin - baseline). The posterior predictive p-value is
P(T_rep >= T_obs); values near 0 or 1 indicate misfit.

Outputs, in <bayes dir>/posterior_predictive_checks/:
  ppc_pvalues.csv   one row per model x task x statistic
  ppc_summary.csv   per metric and statistic, over the 32 unit x task checks
                    (median p, number of p > 0.975 and p < 0.025, median ratio of
                    replicated to observed statistic) -- Table S7

Usage: python bayes_posterior_predictive_checks.py [--bayes-dir DIR] [--out-dir DIR]
"""
import argparse
import os

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

import bayes_models as bm

STATISTICS = ["mean_ses01", "mean_ses02", "mean_diff", "sd_ses01", "sd_ses02", "sd_diff"]


def paired_index(data, task):
    """Row positions of the baseline and psilocybin observations of each subject."""
    t = data[data.task == task]
    i1 = t[t.condition == 0].reset_index().set_index("subject")
    i2 = t[t.condition == 1].reset_index().set_index("subject")
    subj = sorted(set(i1.index) & set(i2.index))
    return i1.loc[subj, "index"].values, i2.loc[subj, "index"].values


def ppp_rows(unit, metric, data, yobs, yrep):
    rows = []
    for task in bm.TASKS:
        i1, i2 = paired_index(data, task)
        stats = {
            "mean_ses01": lambda y: y[..., i1].mean(-1), "mean_ses02": lambda y: y[..., i2].mean(-1),
            "sd_ses01": lambda y: y[..., i1].std(-1, ddof=1), "sd_ses02": lambda y: y[..., i2].std(-1, ddof=1),
            "mean_diff": lambda y: (y[..., i2] - y[..., i1]).mean(-1),
            "sd_diff": lambda y: (y[..., i2] - y[..., i1]).std(-1, ddof=1),
        }
        for name, f in stats.items():
            t_obs, t_rep = f(yobs), f(yrep)
            rows.append(dict(metric=metric, unit=unit, task=task, statistic=name,
                             observed=float(t_obs), rep_mean=float(t_rep.mean()),
                             ratio_rep_to_obs=float(t_rep.mean() / t_obs) if t_obs else np.nan,
                             ppp=float((t_rep >= t_obs).mean())))
    return rows


def summary_table(ppp):
    rows = []
    for metric in bm.METRICS:
        for stat in STATISTICS:
            s = ppp[(ppp.metric == metric) & (ppp.statistic == stat)]
            rows.append(dict(metric=metric, statistic=stat, n_checks=len(s),
                             median_p=s.ppp.median(),
                             n_p_above_0975=int((s.ppp > 0.975).sum()),
                             n_p_below_0025=int((s.ppp < 0.025).sum()),
                             # the ratio is unstable when the observed mean change is near 0
                             median_ratio_rep_to_obs=np.nan if stat == "mean_diff"
                             else s.ratio_rep_to_obs.median()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bayes-dir", default=bm.BAYES_ROOT, help="main-model traces")
    ap.add_argument("--out-dir", default=None,
                    help="default: <bayes-dir>/posterior_predictive_checks")
    a = ap.parse_args()
    out_dir = a.out_dir or os.path.join(a.bayes_dir, "posterior_predictive_checks")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for metric in bm.METRICS:
        for unit in ["between_network"] + bm.NETWORKS:
            print(f"{metric} / {unit}", flush=True)
            data = bm.load_unit(unit, metric).reset_index(drop=True)
            trace = az.from_netcdf(bm.trace_path(unit, metric, a.bayes_dir))
            with bm.build_model(data, metric):
                pp = pm.sample_posterior_predictive(trace, var_names=["y"], random_seed=bm.SEED,
                                                    progressbar=False)
            yrep = pp.posterior_predictive["y"].values.reshape(-1, len(data))
            yobs = bm.observed(data, metric).astype(float)
            rows += ppp_rows(unit, metric, data, yobs, yrep)

    ppp = pd.DataFrame(rows)
    ppp.to_csv(os.path.join(out_dir, "ppc_pvalues.csv"), index=False)
    summ = summary_table(ppp)
    summ.to_csv(os.path.join(out_dir, "ppc_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
