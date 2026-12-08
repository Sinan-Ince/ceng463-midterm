"""Q5 - CV comparison, robustness, paired bootstrap, multi-criteria selection, ONE final test evaluation.
All candidates are the frozen, tuned pipelines saved by q2_classifiers.py and q4_trees_ensembles.py."""
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import clone
import sklearn
sklearn.set_config(working_memory=256)  # MB per distance-matrix chunk (kNN)
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from common import ADULT_CAT, ADULT_NUM, FIGS, ROOT, SEED, TABLES, Timer, adult_splits, save_json, save_table

MODELS = ROOT / "results" / "models"
X_tr, X_va, X_te, y_tr, y_va, y_te = adult_splits()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

CANDS = {
    "LogReg": "q2_LogReg", "NaiveBayes": "q2_NaiveBayes", "kNN": "q2_kNN",
    "DecisionTree": "q4_DecisionTree", "RandomForest": "q4_RandomForest",
    "AdaBoost": "q4_AdaBoost", "GradientBoosting": "q4_GradientBoosting",
}
models = {k: joblib.load(MODELS / f"{v}.joblib") for k, v in CANDS.items()}

# ------------------------------------------- (a) CV mean/std + out-of-fold preds ----
def run_fold(m, tr_i, te_i):
    mm = clone(m).fit(X_tr.iloc[tr_i], y_tr[tr_i])
    return te_i, mm.predict(X_tr.iloc[te_i]), mm.predict_proba(X_tr.iloc[te_i])[:, 1]


folds = list(cv.split(X_tr, y_tr))
oof_pred, oof_proba, fold_rows = {}, {}, []
for name, m in models.items():
    # kNN builds large distance matrices: 5 parallel folds hit the 9 GB cap (OOM) -> run its folds serially
    out = Parallel(n_jobs=1 if name == "kNN" else 5)(delayed(run_fold)(m, tr_i, te_i) for tr_i, te_i in folds)
    p, pr = np.zeros(len(y_tr), int), np.zeros(len(y_tr))
    for k, (te_i, pp, ppr) in enumerate(out):
        p[te_i], pr[te_i] = pp, ppr
        fold_rows.append({"model": name, "fold": k + 1, "f1_macro": f1_score(y_tr[te_i], pp, average="macro"),
                          "accuracy": accuracy_score(y_tr[te_i], pp)})
    oof_pred[name], oof_proba[name] = p, pr
    print("cv", name, flush=True)
folds_df = pd.DataFrame(fold_rows)
save_table(folds_df.pivot(index="fold", columns="model", values="f1_macro").reset_index(), "q5_cv_folds")
cv_sum = folds_df.groupby("model").agg(cv_f1_mean=("f1_macro", "mean"), cv_f1_std=("f1_macro", "std"),
                                       cv_acc_mean=("accuracy", "mean"), cv_acc_std=("accuracy", "std"))
cv_sum = cv_sum.loc[list(CANDS)]
save_table(cv_sum.reset_index(), "q5_cv_summary")
fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([folds_df[folds_df.model == n].f1_macro for n in CANDS], tick_labels=list(CANDS))
ax.set_ylabel("Macro-F1 per CV fold"); ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(FIGS / "q5_cv_box.pdf"); plt.close(fig)

# frozen candidates: fitted once on the training split
fitted, fit_time, pred_time = {}, {}, {}
for name, m in models.items():
    mm = clone(m)
    with Timer() as t:
        mm.fit(X_tr, y_tr)
    fitted[name], fit_time[name] = mm, t.s
    with Timer() as t:
        mm.predict(X_va)
    pred_time[name] = t.s

# ------------------------------------------------ (b) robustness on validation ----
# Scenario 1 (main): Gaussian measurement noise on numeric features,
#   x' = x + s * sd_train(x) * z, z ~ N(0,1) drawn ONCE (same z for every model), clipped to train range.
# Scenario 2 (extra): features missing completely at random at rate r (same mask for every model).
SEVERITIES = [0.0, 0.1, 0.25, 0.5, 1.0]
MISS_RATES = [0.0, 0.1, 0.2, 0.4]
rng = np.random.default_rng(SEED)
Z = rng.standard_normal((len(X_va), len(ADULT_NUM)))
U = rng.random(X_va.shape)
sd = X_tr[ADULT_NUM].std().to_numpy()
lo, hi = X_tr[ADULT_NUM].min().to_numpy(), X_tr[ADULT_NUM].max().to_numpy()


def noisy(s):
    Xn = X_va.copy()
    Xn[ADULT_NUM] = np.clip(X_va[ADULT_NUM].to_numpy(float) + s * sd * Z, lo, hi)
    return Xn


def missing(r):
    Xm = X_va.copy().astype(object)
    Xm = Xm.mask(U < r)
    Xm[ADULT_NUM] = Xm[ADULT_NUM].astype(float)
    for c in ADULT_CAT:
        Xm[c] = Xm[c].where(Xm[c].notna(), np.nan)
    return Xm


rob_rows = []
for scen, levels, fn in [("numeric_noise", SEVERITIES, noisy), ("missing_rate", MISS_RATES, missing)]:
    for lev in levels:
        Xc = fn(lev)
        for name, mm in fitted.items():
            p = mm.predict(Xc)
            rob_rows.append({"scenario": scen, "severity": lev, "model": name,
                             "f1_macro": f1_score(y_va, p, average="macro"),
                             "accuracy": accuracy_score(y_va, p)})
    print("robustness", scen, flush=True)
rob = pd.DataFrame(rob_rows)
save_table(rob.pivot_table(index=["scenario", "severity"], columns="model", values="f1_macro").reset_index(),
           "q5_robustness")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, scen, xl in [(axes[0], "numeric_noise", "noise severity s (x sd_train)"),
                     (axes[1], "missing_rate", "fraction of feature values set missing")]:
    for name in CANDS:
        g = rob[(rob.scenario == scen) & (rob.model == name)]
        ax.plot(g.severity, g.f1_macro, "o-", label=name)
    ax.set_xlabel(xl); ax.set_ylabel("validation Macro-F1"); ax.set_title(scen)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "q5_robustness.pdf"); plt.close(fig)
noise = rob[rob.scenario == "numeric_noise"].pivot(index="model", columns="severity", values="f1_macro")
robust_score = noise.drop(columns=0.0).mean(axis=1) / noise[0.0]  # retained fraction of clean F1

# ----------------------------------------------- (c) paired bootstrap ----
B = 2000


def paired_bootstrap(y, pa, pb, B=B, seed=SEED):
    r = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(B)
    for b in range(B):
        i = r.integers(0, n, n)
        d[b] = f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro")
    obs = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
    return obs, np.percentile(d, [2.5, 97.5]), float((d <= 0).mean()), d


ranked = cv_sum.sort_values("cv_f1_mean", ascending=False).index.tolist()
pairs = [(ranked[0], ranked[1]), (ranked[0], "LogReg") if ranked[0] != "LogReg" else (ranked[0], ranked[2])]
boot_rows, dists = [], {}
for a, b in pairs:
    for src, y, pa, pb in [("OOF (train, 5-fold)", y_tr, oof_pred[a], oof_pred[b]),
                           ("validation", y_va, fitted[a].predict(X_va), fitted[b].predict(X_va))]:
        obs, ci, p_le0, d = paired_bootstrap(y, pa, pb)
        dists[(a, b, src)] = d
        boot_rows.append({"model_A": a, "model_B": b, "predictions": src, "n": len(y), "B": B,
                          "sampling_unit": "individual example (row), resampled with replacement, paired",
                          "obs_diff_f1": obs, "ci95_low": ci[0], "ci95_high": ci[1],
                          "frac_boot_diff_le_0": p_le0})
    print("bootstrap", a, b, flush=True)
save_table(pd.DataFrame(boot_rows), "q5_bootstrap")
fig, axes = plt.subplots(1, len(dists), figsize=(4 * len(dists), 3.4))
for ax, ((a, b, src), d) in zip(axes, dists.items()):
    ax.hist(d, bins=50); ax.axvline(0, c="k", ls="--")
    ax.set_title(f"{a} - {b}\n{src}", fontsize=8); ax.set_xlabel("Macro-F1 difference")
fig.tight_layout(); fig.savefig(FIGS / "q5_bootstrap.pdf"); plt.close(fig)

# ------------------------------------------- (d) multi-criteria selection ----
# Ordinal judgements (1 = worst, 5 = best). These are the AUTHOR's choices and must be justified in the report.
INTERPRETABILITY = {"LogReg": 5, "NaiveBayes": 4, "kNN": 2, "DecisionTree": 4, "RandomForest": 2,
                    "AdaBoost": 2, "GradientBoosting": 1}
IMPL_SIMPLICITY = {"LogReg": 5, "NaiveBayes": 3, "kNN": 4, "DecisionTree": 5, "RandomForest": 4,
                   "AdaBoost": 3, "GradientBoosting": 3}
BASE_W = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "train_cost": 0.05,
          "inference_cost": 0.10, "simplicity": 0.10}

raw = pd.DataFrame({
    "cv_f1_mean": cv_sum["cv_f1_mean"],
    "robust_retained_f1": robust_score,
    "interpretability_1to5": pd.Series(INTERPRETABILITY),
    "train_time_s": pd.Series(fit_time),
    "inference_time_s_val": pd.Series(pred_time),
    "simplicity_1to5": pd.Series(IMPL_SIMPLICITY),
}).loc[list(CANDS)]


def minmax(s, higher_better=True):
    s = s if higher_better else -np.log10(s)  # costs on log scale
    return (s - s.min()) / (s.max() - s.min())


norm = pd.DataFrame({"performance": minmax(raw.cv_f1_mean), "robustness": minmax(raw.robust_retained_f1),
                     "interpretability": minmax(raw.interpretability_1to5),
                     "train_cost": minmax(raw.train_time_s, False),
                     "inference_cost": minmax(raw.inference_time_s_val, False),
                     "simplicity": minmax(raw.simplicity_1to5)})


def score(w):
    w = pd.Series(w)[norm.columns]
    return norm.mul(w / w.sum(), axis=1).sum(axis=1)


mc = raw.join(norm.add_prefix("norm_"))
mc["weighted_score_base"] = score(BASE_W)
save_table(mc.reset_index(names="model"), "q5_multicriteria")

SCHEMES = {
    "base": BASE_W,
    "equal": {k: 1 for k in BASE_W},
    "performance_only": {**{k: 0 for k in BASE_W}, "performance": 1},
    "performance_heavy": {**BASE_W, "performance": 0.7, "robustness": 0.1, "interpretability": 0.05,
                          "train_cost": 0.05, "inference_cost": 0.05, "simplicity": 0.05},
    "robustness_heavy": {**BASE_W, "robustness": 0.5, "performance": 0.3},
    "interpretability_heavy": {**BASE_W, "interpretability": 0.4, "performance": 0.3},
    "cost_heavy": {**BASE_W, "train_cost": 0.2, "inference_cost": 0.3, "performance": 0.3},
}
sens = pd.DataFrame({k: score(w) for k, w in SCHEMES.items()})
sens_tbl = sens.T.assign(winner=sens.idxmax())
save_table(sens_tbl.reset_index(names="weight_scheme"), "q5_sensitivity")
rng = np.random.default_rng(SEED)
W = rng.dirichlet(np.ones(len(BASE_W)), 5000)
winners = pd.Series([norm.mul(w, axis=1).sum(axis=1).idxmax() for w in W]).value_counts(normalize=True)
# local perturbation around the base weights: each weight x U(0.5, 1.5), renormalised
Wl = np.array(list(BASE_W.values())) * rng.uniform(0.5, 1.5, (5000, len(BASE_W)))
Wl /= Wl.sum(axis=1, keepdims=True)
local = pd.Series([norm.mul(w, axis=1).sum(axis=1).idxmax() for w in Wl]).value_counts(normalize=True)
save_table(pd.DataFrame({"win_share_dirichlet_uniform": winners, "win_share_base_pm50pct": local})
           .fillna(0).reset_index(names="model"), "q5_sensitivity_random")

SELECTED = score(BASE_W).idxmax()
rule = {"selection_rule": "highest weighted multi-criteria score with BASE_W; ties -> higher CV Macro-F1",
        "base_weights": BASE_W, "interpretability": INTERPRETABILITY, "simplicity": IMPL_SIMPLICITY,
        "selected_model": SELECTED, "frozen_hyperparameters": {
            n: {k: str(v) for k, v in m["clf"].get_params().items()
                if k in ("C", "class_weight", "alpha", "n_neighbors", "weights", "p", "criterion", "max_depth",
                         "min_samples_leaf", "ccp_alpha", "n_estimators", "max_features", "learning_rate")}
            for n, m in models.items()}}
(TABLES / "q5_frozen_rule.json").write_text(json.dumps(rule, indent=2))  # written BEFORE touching test
print("selected:", SELECTED, flush=True)

# ------------------------------------- (e) ONE final evaluation on the test set ----
test_rows = []
for name, mm in fitted.items():
    p = mm.predict(X_te)
    pr = mm.predict_proba(X_te)[:, 1]
    cm = confusion_matrix(y_te, p)
    test_rows.append({"model": name, "selected": name == SELECTED,
                      "test_accuracy": accuracy_score(y_te, p), "test_f1_macro": f1_score(y_te, p, average="macro"),
                      "test_recall_<=50K": cm[0, 0] / cm[0].sum(), "test_recall_>50K": cm[1, 1] / cm[1].sum(),
                      "test_roc_auc": roc_auc_score(y_te, pr), "test_pr_auc": average_precision_score(y_te, pr),
                      "val_f1_macro": f1_score(y_va, mm.predict(X_va), average="macro"),
                      "cv_f1_mean": cv_sum.loc[name, "cv_f1_mean"]})
test = pd.DataFrame(test_rows)
# bootstrap CI of the selected model's test Macro-F1 (uncertainty of the final number)
ps = fitted[SELECTED].predict(X_te)
r = np.random.default_rng(SEED)
bs = [f1_score(y_te[i], ps[i], average="macro") for i in (r.integers(0, len(y_te), len(y_te)) for _ in range(B))]
save_table(test, "q5_test_results")
save_json({"selected_model": SELECTED, "test_f1_macro_selected": float(test.set_index("model").loc[SELECTED, "test_f1_macro"]),
           "test_f1_ci95": list(np.percentile(bs, [2.5, 97.5])), "n_test": len(y_te), "B": B,
           "split_sizes": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)}}, "q5_summary")
print(cv_sum.to_string()); print(mc.to_string()); print(sens_tbl.to_string()); print(winners, local)
print(pd.DataFrame(boot_rows).to_string()); print(test.to_string())
