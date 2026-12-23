#!/usr/bin/env python3
"""Mixed models of the Ising temperature change vs ego-dissolution (EDI) ratings, pooled over
tasks, for the whole brain and each of the 7 networks (Figure 6).

Model (ML fit), one per brain measure:
    delta_T ~ X_z * C(task, Sum) + (1 | subject)
  - delta_T = ses-02 minus ses-01 temperature, final paired subjects per task
  - X_z = predictor z-scored across the included subjects (slope per 1 SD)
  - Sum coding: the X_z coefficient is the slope averaged over tasks
  - Random subject intercept: X is one value per subject, repeated over up to 4 tasks
Task dependence of the slope: 3-df likelihood-ratio test against
delta_T ~ X_z + C(task, Sum) + (1 | subject). Per-task slopes from the cell-means form
delta_T ~ 0 + C(task) + C(task):X_z + (1 | subject).

Predictor X: EDI_ONE, the ego-dissolution rating given immediately after the MRI, before EEG
setup (derivatives/phenotype/scored/ses-02/EDI.tsv). The same file has EDI_TWO, rated at the
end of the session; set PREDICTOR = "EDI_TWO" to use it instead.
p_step_down: whole brain = raw p (single test); networks = BH-FDR across the 7 networks.
"""

from config import PROJECT_ROOT  # machine-specific paths (see config.py)
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2

PAIRED_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_paired_subjects.json")
RESULTS_ROOT = (PROJECT_ROOT + "/results_phase_connectome/tedana_surface/"
                "energy_landscape/elapy_output")
WHOLEBRAIN_CSV_TMPL = RESULTS_ROOT + "/{task}_schaefer300_full/personalized_ising_temperature_ruffini_code.csv"
NETWORK_CSV_TMPL = (RESULTS_ROOT + "/{task}_schaefer300_wholenetwork/{net}/"
                    "personalized_ising_temperature_ruffini_code.csv")
TASKS = ["rest", "meditation", "music", "movie"]
NETWORKS = ["Vis", "Default", "DorsAttn", "Cont", "SalVentAttn", "SomMot", "Limbic"]
EDI_TSV = PROJECT_ROOT + "/ds006110-1.2.1/derivatives/phenotype/scored/ses-02/EDI.tsv"
OUT_DIR = RESULTS_ROOT + "/ising_temperature_acute_experience"
PREDICTOR = "EDI_ONE"   # or "EDI_TWO"


def bh_fdr(pvals):
    pvals = np.asarray(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def load_temperature(csv_path, paired):
    """Per subject: temperature at ses-02 and its change from ses-01 (paired subjects only)."""
    df = pd.read_csv(csv_path)
    wide = df.pivot(index="subject", columns="session", values="temperature").dropna()
    wide = wide.loc[wide.index.isin(paired)]
    return pd.DataFrame({"T_ses02": wide["ses-02"],
                         "delta_T": wide["ses-02"] - wide["ses-01"]}).reset_index()


def load_predictors():
    edi = pd.read_csv(EDI_TSV, sep="\t")[["participant_id", "EDI_ONE", "EDI_TWO"]]
    return edi.rename(columns={"participant_id": "subject"})


def load_delta_long(label, paired):
    parts = []
    for task in TASKS:
        csv_path = (WHOLEBRAIN_CSV_TMPL.format(task=task) if label == "whole-brain"
                    else NETWORK_CSV_TMPL.format(task=task, net=label))
        df = load_temperature(csv_path, set(paired[task]))[["subject", "delta_T"]]
        df["task"] = task
        parts.append(df)
    return pd.concat(parts)


def add_z(long, cols):
    """z-score each per-subject predictor across subjects (not scans)."""
    subj = long.drop_duplicates("subject")
    for c in cols:
        long[f"{c}_z"] = (long[c] - subj[c].mean()) / subj[c].std()
    return long


def fit(formula, data):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = smf.mixedlm(formula, data, groups=data["subject"]).fit(reml=False)
    return res, any("converge" in str(x.message).lower() for x in w)


def run_mixed(long, x, y="delta_T"):
    """Task-averaged slope, interaction LRT and per-task slopes of y on x_z."""
    full, warn_full = fit(f"{y} ~ {x}_z * C(task, Sum)", long)
    reduced, warn_red = fit(f"{y} ~ {x}_z + C(task, Sum)", long)
    cells, _ = fit(f"{y} ~ 0 + C(task) + C(task):{x}_z", long)
    lr = 2 * (full.llf - reduced.llf)
    row = dict(n_subjects=long["subject"].nunique(), n_obs=len(long),
               beta_avg=full.params[f"{x}_z"], se_avg=full.bse[f"{x}_z"], p_avg=full.pvalues[f"{x}_z"],
               LR_interaction=lr, p_interaction=chi2.sf(lr, df=long["task"].nunique() - 1),
               convergence_warning=warn_full or warn_red)
    for task in TASKS:
        key = f"C(task)[{task}]:{x}_z"
        row[f"beta_{task}"] = cells.params[key]
        row[f"p_{task}"] = cells.pvalues[key]
    return row


def add_step_down(res, p_col):
    res["p_step_down"] = res[p_col]
    nets = ~res["comparison"].isin(["whole-brain", "between-network"])
    res.loc[nets, "p_step_down"] = bh_fdr(res.loc[nets, p_col].values)
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paired = json.load(open(PAIRED_JSON))
    preds = load_predictors()

    rows = []
    for label in ["whole-brain"] + NETWORKS:
        long = load_delta_long(label, paired).merge(preds[["subject", PREDICTOR]], on="subject").dropna()
        rows.append(dict(comparison=label, **run_mixed(add_z(long, [PREDICTOR]), PREDICTOR)))

    res = add_step_down(pd.DataFrame(rows), "p_avg")
    res.to_csv(f"{OUT_DIR}/mixedmodel_delta_T_{PREDICTOR}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n===== {PREDICTOR} =====")
    print(res[["comparison", "n_subjects", "n_obs", "beta_avg", "se_avg", "p_avg", "p_step_down",
               "p_interaction", "convergence_warning"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nsaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
