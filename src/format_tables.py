"""Formatting only: re-renders two wide Q5 tables from their saved CSVs into narrower LaTeX tables.
Reads results/tables/*.csv, never recomputes anything (so the test set is not touched again)."""
import pandas as pd
from common import TABLES

b = pd.read_csv(TABLES / "q5_bootstrap.csv").drop(columns=["sampling_unit"])
b.to_latex(TABLES / "q5_bootstrap_compact.tex", index=False, float_format=lambda v: "%.4f" % v, escape=True)

m = pd.read_csv(TABLES / "q5_multicriteria.csv")
raw = m[["model", "cv_f1_mean", "robust_retained_f1", "interpretability_1to5", "train_time_s",
         "inference_time_s_val", "simplicity_1to5"]]
raw.to_latex(TABLES / "q5_multicriteria_raw.tex", index=False, float_format=lambda v: "%.4f" % v, escape=True)
norm = m[["model"] + [c for c in m.columns if c.startswith("norm_")] + ["weighted_score_base"]]
norm.columns = [c.replace("norm_", "") for c in norm.columns]
norm.to_latex(TABLES / "q5_multicriteria_norm.tex", index=False, float_format=lambda v: "%.3f" % v, escape=True)
