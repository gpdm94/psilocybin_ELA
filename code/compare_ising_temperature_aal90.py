#!/usr/bin/env python3
"""AAL-90 whole-brain Ising temperature compared with the Schaefer-300 result, on the
final paired subjects.

  1. Group effect per task: ses-02 vs ses-01 (Wilcoxon, paired t, % change), AAL-90
     (mean- and median-threshold binarization) next to Schaefer-300.
  2. Subject-level agreement with Schaefer-300: Spearman rho of ses-01, ses-02 and
     delta temperature, per task.
  3. EDI mixed model (PREDICTOR, EDI_ONE) on delta temperature (same model as
     mixedmodel_ising_temperature_edi.run_mixed), per atlas and binarization.
Raw p-values (one whole-brain test per atlas and binarization).
"""
import json

import pandas as pd
from scipy.stats import spearmanr, wilcoxon, ttest_rel

from mixedmodel_ising_temperature_edi import (PAIRED_JSON, RESULTS_ROOT, WHOLEBRAIN_CSV_TMPL, TASKS,
                                             load_predictors, add_z, run_mixed, PREDICTOR)

AAL_CSV_TMPL = RESULTS_ROOT + "/{task}_aal90_{binarization}/personalized_ising_temperature_ruffini_code.csv"
OUT_DIR = RESULTS_ROOT
SOURCES = {"schaefer300": lambda task: WHOLEBRAIN_CSV_TMPL.format(task=task),
           "aal90_mean": lambda task: AAL_CSV_TMPL.format(task=task, binarization="mean"),
           "aal90_median": lambda task: AAL_CSV_TMPL.format(task=task, binarization="median")}


def load_wide(csv_path, paired):
    df = pd.read_csv(csv_path)
    wide = df.pivot(index="subject", columns="session", values="temperature").dropna()
    wide = wide.loc[wide.index.isin(paired)]
    wide["delta"] = wide["ses-02"] - wide["ses-01"]
    return wide


def main():
    paired = json.load(open(PAIRED_JSON))
    wides = {(src, task): load_wide(path(task), set(paired[task])) for src, path in SOURCES.items() for task in TASKS}

    group_rows, agree_rows = [], []
    for task in TASKS:
        for src in SOURCES:
            w = wides[(src, task)]
            group_rows.append(dict(task=task, source=src, n=len(w),
                                   mean_ses01=w["ses-01"].mean(), mean_ses02=w["ses-02"].mean(),
                                   pct_change=100 * w["delta"].mean() / w["ses-01"].mean(),
                                   p_wilcoxon=wilcoxon(w["ses-02"], w["ses-01"]).pvalue,
                                   p_ttest=ttest_rel(w["ses-02"], w["ses-01"]).pvalue))
        ref = wides[("schaefer300", task)]
        for src in ["aal90_mean", "aal90_median"]:
            w = wides[(src, task)].loc[ref.index]
            row = dict(task=task, source=src)
            for col in ["ses-01", "ses-02", "delta"]:
                row[f"rho_{col}"] = spearmanr(w[col], ref[col]).correlation
            agree_rows.append(row)
        w_mean, w_med = wides[("aal90_mean", task)], wides[("aal90_median", task)].loc[wides[("aal90_mean", task)].index]
        agree_rows.append(dict(task=task, source="aal90_mean_vs_median",
                               **{f"rho_{c}": spearmanr(w_mean[c], w_med[c]).correlation
                                  for c in ["ses-01", "ses-02", "delta"]}))

    preds = load_predictors()[["subject", PREDICTOR]]
    mixed_rows = []
    for src in SOURCES:
        parts = []
        for task in TASKS:
            d = wides[(src, task)]["delta"].rename("delta_T").reset_index()
            d["task"] = task
            parts.append(d)
        long = pd.concat(parts).merge(preds, on="subject").dropna()
        mixed_rows.append(dict(source=src, **run_mixed(add_z(long, [PREDICTOR]), PREDICTOR)))
    mixed = pd.DataFrame(mixed_rows)
    sd = preds.loc[preds["subject"].isin(long["subject"]), PREDICTOR].std()
    mixed["beta_per_EDI_point"] = mixed["beta_avg"] / sd

    fmt = lambda x: f"{x:.4g}"
    pd.set_option("display.width", 250)
    for name, df in [("group_effect", pd.DataFrame(group_rows)), ("agreement_with_schaefer300", pd.DataFrame(agree_rows)),
                     (f"mixedmodel_{PREDICTOR}", mixed)]:
        df.to_csv(f"{OUT_DIR}/ising_temperature_aal90_{name}.csv", index=False)
        print(f"\n===== {name} =====")
        print(df.to_string(index=False, float_format=fmt))
    print(f"\nsaved to {OUT_DIR}/ising_temperature_aal90_*.csv")


if __name__ == "__main__":
    main()
