"""Joint hierarchical model across the 7 networks (Figure S15, Tables S8-S9).

One model per metric, fitted to the within-network data of all 7 networks together.
Each network's psilocybin effect is partially pooled toward a global effect, so
networks can be compared directly through posterior contrasts.

  eta[j,n,t,c] = gamma[n,t] + alpha[j,n] + beta[n,t] * c
  alpha[j,n]   = sigma_alpha[n] * z[j,n]                 subject intercepts per network
  beta[n,t]    = mu_net[n] + sigma_beta[n] * v[n,t]      task effects within a network
  mu_net[n]    = mu_global + tau * u[n]                  network effects, pooled
  Gaussian: y ~ Normal(eta, sigma_resid[n]);  distinct states: y ~ NB(exp(eta), phi[n])

Scale: transition rate and mean energy are divided by each network's pooled within-task
baseline SD s_n (between-subject SD within each task at baseline, pooled over tasks), so
effects are in baseline-SD units. Distinct states are on the log scale (log ratio).
Priors are those of the main models with s_y = 1:
  gamma ~ N(baseline mean, 2) [distinct states: N(log baseline mean, 1)];
  sigma_alpha ~ HN(1); mu_global ~ N(0, 1); tau ~ HN(0.5); sigma_beta ~ HN(0.5);
  sigma_resid ~ HN(1); phi ~ Gamma(2, 0.1); z, v, u ~ N(0, 1) (non-centred).

Outputs, in <MEM output>/bayes_joint_network_schaefer300/:
  <metric>_trace.nc, <metric>_network_scale.csv  (fit; cached)
  joint_network_effects.csv    mu_global, tau and each network's effect (mean, 95% HDI,
                               pd), next to the separate main model converted to the
                               same units (Table S8)
  joint_network_contrasts.csv  all 21 pairwise differences between network effects
                               (Table S9)

Usage:
  python bayes_joint_network_model.py --metric transition_rate     # fit one metric
  python bayes_joint_network_model.py --summarize                  # tables, all metrics
"""
import argparse
import itertools
import os

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

import bayes_models as bm

OUT_DIR = os.path.join(bm.MEM_ROOT, "bayes_joint_network_schaefer300")
NETWORKS = ["Vis", "Default", "DorsAttn", "Cont", "SalVentAttn", "SomMot", "Limbic"]  # order of mu_net
SEED = 42


def load(metric):
    """Long table over the 7 networks; Gaussian values divided by s_n."""
    parts, scale = [], {}
    for n in NETWORKS:
        d = bm.load_within(n, metric).copy()
        d["network"] = n
        if metric not in bm.COUNT_METRICS:
            b = d[d.condition == 0]
            var, cnt = b.groupby("task")["value"].var(ddof=1), b.groupby("task")["value"].size()
            s = float(np.sqrt(((cnt - 1) * var).sum() / (cnt - 1).sum()))
            d["value"] = d["value"] / s
            scale[n] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True), scale


def build(data, metric):
    count = metric in bm.COUNT_METRICS
    subjects = sorted(data.subject.unique())
    j = data.subject.map({s: i for i, s in enumerate(subjects)}).values
    n = data.network.map({k: i for i, k in enumerate(NETWORKS)}).values
    t = data.task.map({k: i for i, k in enumerate(bm.TASKS)}).values
    c = data.condition.values.astype(float)
    N, T, J = len(NETWORKS), len(bm.TASKS), len(subjects)
    base = (data[data.condition == 0].groupby(["network", "task"])["value"].mean()
            .unstack().reindex(index=NETWORKS, columns=bm.TASKS).values)
    model = pm.Model()
    with model:
        if count:
            gamma = pm.Normal("gamma", mu=np.log(np.clip(base, 1e-3, None)), sigma=1.0, shape=(N, T))
        else:
            gamma = pm.Normal("gamma", mu=base, sigma=2.0, shape=(N, T))
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1.0, shape=N)
        z = pm.Normal("z", 0, 1, shape=(J, N))
        alpha = sigma_alpha[None, :] * z
        mu_global = pm.Normal("mu_global", 0, 1.0)
        tau = pm.HalfNormal("tau", sigma=0.5)
        u = pm.Normal("u", 0, 1, shape=N)
        mu_net = pm.Deterministic("mu_net", mu_global + tau * u)
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=0.5, shape=N)
        v = pm.Normal("v", 0, 1, shape=(N, T))
        beta = pm.Deterministic("beta", mu_net[:, None] + sigma_beta[:, None] * v)
        eta = gamma[n, t] + alpha[j, n] + beta[n, t] * c
        if count:
            phi = pm.Gamma("nb_alpha", alpha=2.0, beta=0.1, shape=N)
            pm.NegativeBinomial("y", mu=pm.math.exp(eta), alpha=phi[n],
                                observed=data.value.values.astype(int))  # same cast as the main models
        else:
            sigma_resid = pm.HalfNormal("sigma_resid", sigma=1.0, shape=N)
            pm.Normal("y", mu=eta, sigma=sigma_resid[n], observed=data.value.values)
    return model


def fit(metric, out_dir, draws=2000, tune=4000, target_accept=0.99):
    os.makedirs(out_dir, exist_ok=True)
    data, scale = load(metric)
    pd.Series(scale, name="baseline_sd").to_csv(os.path.join(out_dir, f"{metric}_network_scale.csv"))
    print(f"{metric}: {len(data)} observations, {data.subject.nunique()} subjects", flush=True)
    path = os.path.join(out_dir, f"{metric}_trace.nc")
    if os.path.exists(path):
        print("cached", path)
        return
    with build(data, metric):
        tr = pm.sample(draws=draws, tune=tune, chains=4, cores=4, target_accept=target_accept,
                       random_seed=SEED, progressbar=False)
    tr.to_netcdf(path)
    print("divergences", int(tr.sample_stats["diverging"].values.sum()))


def _hdi(x):
    lo, hi = az.hdi(np.asarray(x), hdi_prob=bm.HDI_PROB)
    return lo, hi


def summarize(out_dir, bayes_dir):
    final = pd.read_csv(os.path.join(bayes_dir, "within", "sweep_summary.csv"))
    eff_rows, con_rows = [], []
    for metric in bm.METRICS:
        tr = az.from_netcdf(os.path.join(out_dir, f"{metric}_trace.nc"))
        p = tr.posterior
        mu = p["mu_net"].values.reshape(-1, len(NETWORKS))
        scale = (pd.read_csv(os.path.join(out_dir, f"{metric}_network_scale.csv"), index_col=0)["baseline_sd"]
                 if metric not in bm.COUNT_METRICS else None)
        s = az.summary(tr, var_names=["mu_global", "tau", "mu_net", "sigma_beta"])
        diag = dict(max_rhat=s["r_hat"].max(), min_ess_bulk=s["ess_bulk"].min(),
                    n_divergences=int(tr.sample_stats["diverging"].values.sum()))
        for name, x in [("global", p["mu_global"].values.ravel()), ("tau", p["tau"].values.ravel())]:
            lo, hi = _hdi(x)
            eff_rows.append(dict(metric=metric, network=name, mean=x.mean(), hdi_low=lo, hdi_high=hi,
                                 pd=max((x > 0).mean(), (x < 0).mean()), **diag))
        for k, net in enumerate(NETWORKS):
            x = mu[:, k]
            lo, hi = _hdi(x)
            f = final[(final.network == net) & (final.metric == metric)].iloc[0]
            conv = 1.0 if scale is None else 1.0 / scale[net]   # separate model -> same units
            eff_rows.append(dict(metric=metric, network=net, mean=x.mean(), hdi_low=lo, hdi_high=hi,
                                 pd=max((x > 0).mean(), (x < 0).mean()), credible=(lo > 0) or (hi < 0),
                                 separate_mean=f.mu_beta_mean * conv, separate_hdi_low=f.mu_beta_hdi_low * conv,
                                 separate_hdi_high=f.mu_beta_hdi_high * conv,
                                 separate_credible=bool(f.hdi_excludes_0), **diag))
        for a_, b_ in itertools.combinations(range(len(NETWORKS)), 2):
            d = mu[:, a_] - mu[:, b_]
            lo, hi = _hdi(d)
            con_rows.append(dict(metric=metric, network_a=NETWORKS[a_], network_b=NETWORKS[b_],
                                 diff_mean=d.mean(), hdi_low=lo, hdi_high=hi,
                                 pd=max((d > 0).mean(), (d < 0).mean()), credible=(lo > 0) or (hi < 0)))
    eff, con = pd.DataFrame(eff_rows), pd.DataFrame(con_rows)
    eff.to_csv(os.path.join(out_dir, "joint_network_effects.csv"), index=False)
    con.to_csv(os.path.join(out_dir, "joint_network_contrasts.csv"), index=False)
    print(eff.round(3).to_string(index=False))
    print(f"saved -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=bm.METRICS, help="fit the joint model for this metric")
    ap.add_argument("--summarize", action="store_true", help="write the tables from the saved fits")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--bayes-dir", default=bm.BAYES_ROOT, help="main models (for the comparison columns)")
    a = ap.parse_args()
    if a.metric:
        fit(a.metric, a.out_dir)
    if a.summarize:
        summarize(a.out_dir, a.bayes_dir)
    if not (a.metric or a.summarize):
        ap.error("give --metric and/or --summarize")


if __name__ == "__main__":
    main()
