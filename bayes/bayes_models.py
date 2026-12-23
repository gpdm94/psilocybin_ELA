"""Bayesian hierarchical models of the psilocybin effect on the MEM metrics.

Shared by run_bayes_main_models.py, bayes_posterior_predictive_checks.py and
bayes_joint_network_model.py.

One model per unit (the between-network model, or one of the 7 Yeo networks) and per
metric, fitted to the four tasks jointly:

    y[j,t,c] ~ gamma_task[t] + alpha_subject[j] + beta_task[t] * c       (c = 1 for psilocybin)
    alpha_subject[j] = sigma_alpha * z_subj[j]                           (non-centred)
    beta_task[t]     = mu_beta + sigma_beta * z_task[t]                  (non-centred)

mu_beta is the population psilocybin effect and beta_task the task-specific effects.

- Distinct states: negative binomial with a log link. Priors are fixed on the log scale:
  gamma_task ~ N(log baseline mean of the task, 1), sigma_alpha ~ HN(1), mu_beta ~ N(0, 1),
  sigma_beta ~ HN(0.5), dispersion ~ Gamma(2, 0.1).
- Transition rate and mean energy: Gaussian. Priors scale with s_y, the SD of the
  baseline (ses-01) observations only: gamma_task ~ N(baseline mean, 2 s_y),
  sigma_alpha ~ HN(s_y), mu_beta ~ N(0, s_y), sigma_beta ~ HN(0.5 s_y), sigma_resid ~ HN(s_y).

Sampling: 4 chains, 4000 tuning + 2000 draws each, target_accept 0.99, seed 42 (PyMC).
Intervals are 95% highest-density intervals (HDI).
"""
from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import os

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

TASKS = ["rest", "meditation", "music", "movie"]          # order of beta_task in the traces
NETWORKS = ["Default", "Vis", "Cont", "DorsAttn", "SalVentAttn", "SomMot", "Limbic"]
UNITS = NETWORKS + ["between_network"]
METRICS = ["n_distinct_states", "transition_rate", "energy_trace_mean"]
COUNT_METRICS = {"n_distinct_states"}
SEED = 42
HDI_PROB = 0.95
SAMPLER = dict(draws=2000, tune=4000, chains=4, target_accept=0.99)

# MEM outputs (from the mem_ising/ scripts) and Bayesian outputs
MEM_ROOT = (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
            "energy_landscape/elapy_output")
BAYES_ROOT = os.path.join(MEM_ROOT, "bayes_final_schaefer300")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _long(rows):
    long = pd.concat(rows, ignore_index=True)
    long["condition"] = (long["session"] == "ses-02").astype(int)
    return long


def load_within(network, metric):
    """Within-network metric per subject and session, averaged over the 500 random
    10-ROI subsets. Only subjects with both sessions in a task are kept."""
    rows = []
    for task in TASKS:
        path = os.path.join(MEM_ROOT, f"{task}_schaefer300", "permutations",
                            f"{network}_per_subject_values.csv")
        df = pd.read_csv(path)
        collapsed = df.groupby(["subject", "session"])[metric].mean().reset_index()
        counts = collapsed.groupby("subject")["session"].nunique()
        collapsed = collapsed[collapsed.subject.isin(counts[counts == 2].index)]
        collapsed["task"] = task
        rows.append(collapsed)
    long = _long(rows).rename(columns={metric: "value"})
    return long[["subject", "task", "session", "condition", "value"]]


def load_between(metric):
    """Between-network metric per subject and session (one fixed model per task)."""
    rows = []
    for task in TASKS:
        path = os.path.join(MEM_ROOT, f"{task}_schaefer300", "between_network", "dynamics.csv")
        df = pd.read_csv(path)[["subject", "session", metric]]
        counts = df.groupby("subject")["session"].nunique()
        df = df[df.subject.isin(counts[counts == 2].index)]
        df["task"] = task
        rows.append(df)
    long = _long(rows).rename(columns={metric: "value"})
    return long[["subject", "task", "session", "condition", "value"]]


def load_unit(unit, metric):
    return load_between(metric) if unit == "between_network" else load_within(unit, metric)


def _indices(data):
    subjects = sorted(data.subject.unique())
    subj_idx = data.subject.map({s: i for i, s in enumerate(subjects)}).values
    task_idx = data.task.map({t: i for i, t in enumerate(TASKS)}).values
    cond = data.condition.values.astype(float)
    return subj_idx, task_idx, cond, len(subjects), len(TASKS)


def observed(data, metric):
    """The values the model sees. Within-network distinct states are averages over the
    500 subsets, so they are truncated to integers for the negative binomial."""
    if metric in COUNT_METRICS:
        return data.value.values.astype(int)
    return data.value.values.astype(float)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def build_count_model(data):
    subj_idx, task_idx, cond, n_subj, n_task = _indices(data)
    y = data.value.values.astype(int)
    baseline = data[data.condition == 0].groupby("task")["value"].mean().reindex(TASKS).values
    log_mean_per_task = np.log(np.clip(baseline, 1e-3, None))
    model = pm.Model()
    with model:
        gamma_task = pm.Normal("gamma_task", mu=log_mean_per_task, sigma=1.0, shape=n_task)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1.0)
        z_subj = pm.Normal("z_subj", mu=0, sigma=1, shape=n_subj)
        alpha_subject = pm.Deterministic("alpha_subject", sigma_alpha * z_subj)
        mu_beta = pm.Normal("mu_beta", mu=0, sigma=1.0)
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=0.5)
        z_task = pm.Normal("z_task", mu=0, sigma=1, shape=n_task)
        beta_task = pm.Deterministic("beta_task", mu_beta + sigma_beta * z_task)
        nb_alpha = pm.Gamma("nb_alpha", alpha=2.0, beta=0.1)
        log_mu = gamma_task[task_idx] + alpha_subject[subj_idx] + beta_task[task_idx] * cond
        pm.NegativeBinomial("y", mu=pm.math.exp(log_mu), alpha=nb_alpha, observed=y)
    return model


def build_gaussian_model(data):
    subj_idx, task_idx, cond, n_subj, n_task = _indices(data)
    y = data.value.values.astype(float)
    sd = data.loc[data.condition == 0, "value"].std()   # baseline-session SD only
    mean_per_task = data[data.condition == 0].groupby("task")["value"].mean().reindex(TASKS).values
    model = pm.Model()
    with model:
        gamma_task = pm.Normal("gamma_task", mu=mean_per_task, sigma=2 * sd, shape=n_task)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=sd)
        z_subj = pm.Normal("z_subj", mu=0, sigma=1, shape=n_subj)
        alpha_subject = pm.Deterministic("alpha_subject", sigma_alpha * z_subj)
        mu_beta = pm.Normal("mu_beta", mu=0, sigma=sd)
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=0.5 * sd)
        z_task = pm.Normal("z_task", mu=0, sigma=1, shape=n_task)
        beta_task = pm.Deterministic("beta_task", mu_beta + sigma_beta * z_task)
        sigma_resid = pm.HalfNormal("sigma_resid", sigma=sd)
        mu = gamma_task[task_idx] + alpha_subject[subj_idx] + beta_task[task_idx] * cond
        pm.Normal("y", mu=mu, sigma=sigma_resid, observed=y)
    return model


def build_model(data, metric):
    return build_count_model(data) if metric in COUNT_METRICS else build_gaussian_model(data)


def fit(data, metric, seed=SEED):
    with build_model(data, metric):
        return pm.sample(random_seed=seed, progressbar=False, **SAMPLER)


def trace_path(unit, metric, root=BAYES_ROOT):
    d = os.path.join(root, "between_network") if unit == "between_network" else os.path.join(root, "within", unit)
    return os.path.join(d, f"{metric}_trace.nc")


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def _pd(x):
    p_pos = float(np.mean(x > 0))
    return p_pos, max(p_pos, 1 - p_pos)


def summarize_trace(trace):
    """Population effect mu_beta (mean, 95% HDI, probability of direction pd),
    task effects beta_task, the probability that all four task effects share a sign,
    and sampler diagnostics."""
    post = trace.posterior
    nuisance = "nb_alpha" if "nb_alpha" in post else "sigma_resid"
    var_names = ["gamma_task", "sigma_alpha", "mu_beta", "sigma_beta", "beta_task", nuisance]
    diag = az.summary(trace, var_names=var_names, kind="diagnostics")
    mu = post["mu_beta"].values.ravel()
    mu_hdi = az.hdi(mu, hdi_prob=HDI_PROB)
    p_pos, pdir = _pd(mu)
    sb = post["sigma_beta"].values.ravel()
    bt = post["beta_task"].values.reshape(-1, len(TASKS))
    row = dict(mu_beta_mean=mu.mean(), mu_beta_sd=mu.std(ddof=1),
               mu_beta_hdi_low=mu_hdi[0], mu_beta_hdi_high=mu_hdi[1],
               mu_beta_p_gt0=p_pos, mu_beta_pd=pdir,
               hdi_excludes_0=bool(mu_hdi[0] > 0 or mu_hdi[1] < 0),
               sigma_beta_median=np.median(sb),
               sigma_beta_hdi_high=az.hdi(sb, hdi_prob=HDI_PROB)[1],
               p_all_tasks_pos=float((bt > 0).all(axis=1).mean()),
               p_all_tasks_neg=float((bt < 0).all(axis=1).mean()),
               max_rhat=float(diag["r_hat"].max()),
               min_ess_bulk=float(diag["ess_bulk"].min()),
               min_ess_tail=float(diag["ess_tail"].min()),
               n_divergences=int(trace.sample_stats.diverging.values.sum()))
    for j, task in enumerate(TASKS):
        h = az.hdi(bt[:, j], hdi_prob=HDI_PROB)
        row[f"beta_{task}_mean"] = bt[:, j].mean()
        row[f"beta_{task}_hdi_low"] = h[0]
        row[f"beta_{task}_hdi_high"] = h[1]
        row[f"beta_{task}_pd"] = _pd(bt[:, j])[1]
    return row
