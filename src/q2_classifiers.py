"""Q2 - Dummy, Logistic Regression, Naive Bayes, k-NN: tuning, metrics, imbalance, error analysis."""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

from common import (ADULT_CAT, ADULT_NUM, FIGS, ROOT, SEED, Timer, adult_splits,
                    make_preprocessor, save_json, save_table)

MODELS = ROOT / "results" / "models"
MODELS.mkdir(parents=True, exist_ok=True)
X_tr, X_va, X_te, y_tr, y_va, y_te = adult_splits()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
SELECT = "f1_macro"  # selection metric for every model


def nb_preprocessor(n_bins=10):
    """Naive Bayes representation: numeric -> quantile bins -> one-hot; categorical -> one-hot.
    Gives count/binary features compatible with Multinomial/Bernoulli NB."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))])
    return ColumnTransformer([("num", num, ADULT_NUM), ("cat", cat, ADULT_CAT)])


class DenseGaussianNB(GaussianNB):
    def fit(self, X, y, **kw):
        return super().fit(X.toarray() if hasattr(X, "toarray") else X, y, **kw)

    def _dense(self, X):
        return X.toarray() if hasattr(X, "toarray") else X

    def predict(self, X):
        return super().predict(self._dense(X))

    def predict_proba(self, X):
        return super().predict_proba(self._dense(X))


searches = {
    "LogReg": (Pipeline([("prep", make_preprocessor()),
                         ("clf", LogisticRegression(max_iter=3000, random_state=SEED))]),
               {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "clf__class_weight": [None, "balanced"]}),
    "NaiveBayes": (Pipeline([("prep", nb_preprocessor()), ("clf", MultinomialNB())]),
                   {"prep__num__bin__n_bins": [5, 10, 20],
                    "clf": [MultinomialNB(), BernoulliNB()],
                    "clf__alpha": [0.01, 0.1, 1.0, 10.0]}),
    "kNN": (Pipeline([("prep", make_preprocessor()), ("clf", KNeighborsClassifier(n_jobs=1))]),
            {"clf__n_neighbors": [5, 15, 31, 51, 101],
             "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]}),
}

grid_rows, best = [], {}
for name, (pipe, grid) in searches.items():
    gs = GridSearchCV(pipe, grid, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy",
                                            "roc_auc": "roc_auc"},
                      refit=SELECT, cv=cv,
                      # kNN: every fit/predict builds large distance matrices -> 16 parallel
                      # workers exhausted RAM (OOM). Limit workers and skip train-fold scoring.
                      n_jobs=4 if name == "kNN" else -1,
                      return_train_score=(name != "kNN"))
    with Timer() as t:
        gs.fit(X_tr, y_tr)
    res = pd.DataFrame(gs.cv_results_)
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_test_f1_macro", "std_test_f1_macro", "mean_train_f1_macro", "mean_test_roc_auc",
        "mean_test_accuracy", "rank_test_f1_macro", "mean_fit_time"]
    res = res[[c for c in keep if c in res.columns]].sort_values("rank_test_f1_macro")
    res.columns = [c.replace("param_clf__", "").replace("param_prep__num__bin__", "").replace("param_", "")
                   for c in res.columns]
    if "clf" in res.columns:
        res["clf"] = res["clf"].map(lambda m: type(m).__name__)
    res = res.astype({c: str for c in res.columns if res[c].dtype == object})
    save_table(res, f"q2_grid_{name}")
    best[name] = gs.best_estimator_
    grid_rows.append({"model": name, "best_params": {k: (type(v).__name__ if hasattr(v, "fit") else v)
                                                     for k, v in gs.best_params_.items()},
                      "cv_f1_macro": gs.best_score_,
                      "cv_f1_std": res.iloc[0]["std_test_f1_macro"],
                      "n_configs": len(res), "search_time_s": t.s})
    print(name, gs.best_params_, round(gs.best_score_, 4), f"{t.s:.1f}s")

# Gaussian NB on scaled one-hot features: representation control for NB
gnb = Pipeline([("prep", make_preprocessor()), ("clf", DenseGaussianNB())])
from sklearn.model_selection import cross_val_score  # noqa: E402
gnb_cv = cross_val_score(gnb, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
grid_rows.append({"model": "GaussianNB (scaled+one-hot, representation control)", "best_params": {},
                  "cv_f1_macro": gnb_cv.mean(), "cv_f1_std": gnb_cv.std(), "n_configs": 1,
                  "search_time_s": np.nan})
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
d_cv = cross_val_score(DummyClassifier(strategy="most_frequent"), X_tr, y_tr, cv=cv, scoring="f1_macro")
grid_rows.append({"model": "Dummy (most frequent)", "best_params": {}, "cv_f1_macro": d_cv.mean(),
                  "cv_f1_std": d_cv.std(), "n_configs": 1, "search_time_s": np.nan})
gsum = pd.DataFrame(grid_rows)
gsum["best_params"] = gsum["best_params"].astype(str)
save_table(gsum, "q2_tuning_summary")

# --------------------------------------------------- (c) validation metrics ----
final = {"Dummy": dummy, **best}
metric_rows, per_class_rows = [], []
fig_cm, axes = plt.subplots(1, 4, figsize=(15, 3.6))
fig_roc, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, m) in zip(axes, final.items()):
    with Timer() as t:
        pred = m.predict(X_va)
    proba = m.predict_proba(X_va)[:, 1]
    metric_rows.append({"model": name, "accuracy": accuracy_score(y_va, pred),
                        "f1_macro": f1_score(y_va, pred, average="macro"),
                        "roc_auc": roc_auc_score(y_va, proba),
                        "pr_auc": average_precision_score(y_va, proba),
                        "predict_time_s": t.s})
    rep = classification_report(y_va, pred, output_dict=True, zero_division=0)
    for cls, lab in [("0", "<=50K"), ("1", ">50K")]:
        per_class_rows.append({"model": name, "class": lab, "precision": rep[cls]["precision"],
                               "recall": rep[cls]["recall"], "f1": rep[cls]["f1-score"],
                               "support": rep[cls]["support"]})
    ConfusionMatrixDisplay(confusion_matrix(y_va, pred), display_labels=["<=50K", ">50K"]).plot(
        ax=ax, colorbar=False)
    ax.set_title(name)
    if name != "Dummy":
        RocCurveDisplay.from_predictions(y_va, proba, name=name, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_va, proba, name=name, ax=ax_pr)
ax_pr.axhline(y_va.mean(), ls="--", c="gray", label="prevalence")
ax_roc.plot([0, 1], [0, 1], ls="--", c="gray")
fig_cm.tight_layout(); fig_cm.savefig(FIGS / "q2_confusion.pdf")
fig_roc.tight_layout(); fig_roc.savefig(FIGS / "q2_roc_pr.pdf")
plt.close("all")
save_table(pd.DataFrame(metric_rows), "q2_val_metrics")
save_table(pd.DataFrame(per_class_rows), "q2_val_per_class")

# ---------------------------------------------- (d) imbalance interventions ----
def undersample(X, y, seed=SEED):
    """Training-only random undersampling of the majority class to 1:1."""
    r = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = r.choice(np.where(y == 0)[0], len(pos), replace=False)
    idx = np.sort(np.concatenate([pos, neg]))
    return X.iloc[idx], y[idx]


X_us, y_us = undersample(X_tr, y_tr)
imb_rows = []
for name, m in best.items():
    variants = {"as tuned": m}
    if name == "LogReg":
        variants["class_weight=None"] = clone(m).set_params(clf__class_weight=None).fit(X_tr, y_tr)
        variants["class_weight=balanced"] = clone(m).set_params(clf__class_weight="balanced").fit(X_tr, y_tr)
    variants["undersampled train (1:1)"] = clone(m).fit(X_us, y_us)
    for v, mm in variants.items():
        pred = mm.predict(X_va)
        cm = confusion_matrix(y_va, pred)
        imb_rows.append({"model": name, "variant": v, "accuracy": accuracy_score(y_va, pred),
                         "f1_macro": f1_score(y_va, pred, average="macro"),
                         "recall_<=50K": cm[0, 0] / cm[0].sum(), "recall_>50K": cm[1, 1] / cm[1].sum(),
                         "FP": cm[0, 1], "FN": cm[1, 0]})
imb_rows.append({"model": "Dummy", "variant": "most frequent", "accuracy": accuracy_score(y_va, dummy.predict(X_va)),
                 "f1_macro": f1_score(y_va, dummy.predict(X_va), average="macro"),
                 "recall_<=50K": 1.0, "recall_>50K": 0.0, "FP": 0, "FN": int(y_va.sum())})
save_table(pd.DataFrame(imb_rows).drop_duplicates(subset=["model", "accuracy", "f1_macro"]), "q2_imbalance")

# ------------------------------------------------------ (e) error analysis ----
val_tbl = pd.DataFrame(metric_rows).set_index("model")
fin_name = val_tbl.drop("Dummy")["f1_macro"].idxmax()  # validation used for dev decisions only
fin = best[fin_name]
proba = fin.predict_proba(X_va)[:, 1]
pred = (proba >= 0.5).astype(int)
err = X_va.copy()
err["true"] = np.where(y_va == 1, ">50K", "<=50K")
err["pred"] = np.where(pred == 1, ">50K", "<=50K")
err["p_>50K"] = proba
err["error"] = np.where(pred == y_va, "correct", np.where(y_va == 1, "FN", "FP"))
wrong = err[err["error"] != "correct"].copy()
wrong["confidence_of_error"] = np.abs(wrong["p_>50K"] - 0.5)
# 10 most confident errors (5 FP + 5 FN) and 6 borderline errors
sample = pd.concat([
    wrong[wrong.error == "FP"].nlargest(5, "confidence_of_error"),
    wrong[wrong.error == "FN"].nlargest(5, "confidence_of_error"),
    wrong.nsmallest(6, "confidence_of_error")])
cols = ["age", "education", "marital-status", "occupation", "relationship", "sex", "hours-per-week",
        "capital-gain", "capital-loss", "workclass", "native-country", "true", "pred", "p_>50K"]
save_table(sample[cols].reset_index(names="val_row"), "q2_error_examples", floatfmt="%.3f")

# error rates by input characteristic (evidence for categorising error patterns)
err["age_bin"] = pd.cut(err["age"], [16, 25, 35, 45, 55, 65, 91])
err["hours_bin"] = pd.cut(err["hours-per-week"], [0, 34, 40, 50, 100])
err["has_capital_gain"] = err["capital-gain"] > 0
err["any_missing"] = X_va[ADULT_CAT].isna().any(axis=1)
err["married"] = err["marital-status"].str.startswith("Married")
grp_rows = []
for col in ["married", "age_bin", "hours_bin", "has_capital_gain", "any_missing", "education", "sex"]:
    g = err.groupby(col, observed=True).agg(n=("error", "size"),
                                            error_rate=("error", lambda s: (s != "correct").mean()),
                                            FP=("error", lambda s: (s == "FP").sum()),
                                            FN=("error", lambda s: (s == "FN").sum()))
    g = g.reset_index().rename(columns={col: "level"})
    g.insert(0, "feature", col)
    g["level"] = g["level"].astype(str)
    grp_rows.append(g)
save_table(pd.concat(grp_rows), "q2_error_by_group", floatfmt="%.3f")

fig, ax = plt.subplots(figsize=(6, 3.5))
for lab, c in [(0, "tab:blue"), (1, "tab:orange")]:
    ax.hist(proba[y_va == lab], bins=40, alpha=.6, color=c, label=["true <=50K", "true >50K"][lab])
ax.axvline(.5, c="k", ls="--")
ax.set_xlabel(f"{fin_name} predicted P(>50K)"); ax.legend()
fig.tight_layout(); fig.savefig(FIGS / "q2_proba_hist.pdf"); plt.close(fig)

for name, m in final.items():
    joblib.dump(m, MODELS / f"q2_{name}.joblib")
save_json({"finalized_for_error_analysis": fin_name, "n_val_errors": int((pred != y_va).sum()),
           "n_FP": int(((pred == 1) & (y_va == 0)).sum()), "n_FN": int(((pred == 0) & (y_va == 1)).sum()),
           "undersampled_train_size": len(y_us)}, "q2_summary")
print(gsum.to_string()); print(val_tbl.to_string())
print(pd.DataFrame(per_class_rows).to_string()); print(pd.DataFrame(imb_rows).to_string())
