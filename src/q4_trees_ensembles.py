"""Q4 - Decision Tree, Random Forest, AdaBoost, Gradient Boosting on the Adult task (same split and
5-fold CV protocol as Q2), with LogReg (best non-tree model of Q2) as reference."""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from common import (ADULT_CAT, ADULT_NUM, FIGS, ROOT, SEED, Timer, adult_splits, make_preprocessor,
                    save_json, save_table)

MODELS = ROOT / "results" / "models"
X_tr, X_va, X_te, y_tr, y_va, y_te = adult_splits()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
SELECT = "f1_macro"
N_JOBS = 6  # bounded parallelism (16 workers exhausted RAM in an earlier run)


def tree_pipe(clf, dense=False):
    # trees do not need scaling; imputation + one-hot still fitted on training folds only
    return Pipeline([("prep", make_preprocessor(scale=False, onehot_dense=dense)), ("clf", clf)])


searches = {
    "DecisionTree": (tree_pipe(DecisionTreeClassifier(random_state=SEED)),
                     {"clf__criterion": ["gini", "entropy"],
                      "clf__max_depth": [3, 5, 8, 12, None],
                      "clf__min_samples_leaf": [1, 10, 50],
                      "clf__ccp_alpha": [0.0, 1e-4, 1e-3]}),
    "RandomForest": (tree_pipe(RandomForestClassifier(random_state=SEED, n_jobs=1)),
                     {"clf__n_estimators": [50, 150, 300],
                      "clf__max_depth": [8, 16, None],
                      "clf__max_features": ["sqrt", 0.3, 0.6]}),
    "AdaBoost": (tree_pipe(AdaBoostClassifier(random_state=SEED), dense=True),
                 {"clf__n_estimators": [50, 100, 200, 400],
                  "clf__learning_rate": [0.1, 0.5, 1.0]}),
    "GradientBoosting": (tree_pipe(GradientBoostingClassifier(random_state=SEED, max_depth=3), dense=True),
                         {"clf__n_estimators": [100, 200, 400],
                          "clf__learning_rate": [0.05, 0.1, 0.3]}),
}

best, tune_rows, cvres = {}, [], {}
for name, (pipe, grid) in searches.items():
    gs = GridSearchCV(pipe, grid, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                      refit=SELECT, cv=cv, n_jobs=N_JOBS, return_train_score=True)
    with Timer() as t:
        gs.fit(X_tr, y_tr)
    res = pd.DataFrame(gs.cv_results_)
    cvres[name] = res
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_train_f1_macro", "mean_test_f1_macro", "std_test_f1_macro", "mean_test_accuracy",
        "rank_test_f1_macro", "mean_fit_time"]
    out = res[keep].sort_values("rank_test_f1_macro")
    out.columns = [c.replace("param_clf__", "") for c in out.columns]
    out = out.astype({c: str for c in out.columns if out[c].dtype == object})
    save_table(out, f"q4_grid_{name}")
    best[name] = gs.best_estimator_
    tune_rows.append({"model": name, "best_params": str({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                      "cv_f1_macro": gs.best_score_, "cv_f1_std": res.loc[gs.best_index_, "std_test_f1_macro"],
                      "cv_train_f1_macro": res.loc[gs.best_index_, "mean_train_f1_macro"],
                      "n_configs": len(res), "search_time_s": t.s})
    print(name, gs.best_params_, round(gs.best_score_, 4), f"{t.s:.0f}s", flush=True)
save_table(pd.DataFrame(tune_rows), "q4_tuning_summary")

# ----------------------------------- (b) gini vs entropy (best of each criterion) ----
dt = cvres["DecisionTree"]
crit = (dt.sort_values("mean_test_f1_macro", ascending=False).groupby("param_clf__criterion").head(1)
        [["param_clf__criterion", "param_clf__max_depth", "param_clf__min_samples_leaf", "param_clf__ccp_alpha",
          "mean_train_f1_macro", "mean_test_f1_macro", "std_test_f1_macro"]])
crit.columns = [c.replace("param_clf__", "") for c in crit.columns]
save_table(crit.astype({c: str for c in crit.columns if crit[c].dtype == object}), "q4_dt_criterion")
# depth curve per criterion (other params at best-for-criterion defaults: leaf=1, ccp=0)
sub = dt[(dt.param_clf__min_samples_leaf == 1) & (dt.param_clf__ccp_alpha == 0.0)].copy()
sub["depth"] = sub.param_clf__max_depth.astype(object).where(sub.param_clf__max_depth.notna(), 40).astype(float)
fig, ax = plt.subplots(figsize=(6, 4))
for c, g in sub.groupby("param_clf__criterion"):
    g = g.sort_values("depth")
    ax.plot(g.depth, g.mean_train_f1_macro, "o--", label=f"{c} train")
    ax.plot(g.depth, g.mean_test_f1_macro, "o-", label=f"{c} CV")
ax.set_xticks([3, 5, 8, 12, 40], ["3", "5", "8", "12", "None"])
ax.set_xlabel("max_depth (min_samples_leaf=1, ccp_alpha=0)"); ax.set_ylabel("Macro-F1"); ax.legend()
fig.tight_layout(); fig.savefig(FIGS / "q4_dt_depth.pdf"); plt.close(fig)

# small interpretable tree (depth 3) + decision paths
small = tree_pipe(DecisionTreeClassifier(max_depth=3, random_state=SEED)).fit(X_tr, y_tr)
fnames = list(small["prep"].get_feature_names_out())
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(small["clf"], feature_names=fnames, class_names=["<=50K", ">50K"], filled=True, impurity=True,
          proportion=False, rounded=True, fontsize=8, ax=ax)
fig.tight_layout(); fig.savefig(FIGS / "q4_small_tree.pdf"); plt.close(fig)
(ROOT / "results" / "tables" / "q4_small_tree.txt").write_text(
    export_text(small["clf"], feature_names=fnames, show_weights=True))
small_val_f1 = f1_score(y_va, small.predict(X_va), average="macro")

# ----------------------------------------- (c) random forest behaviour ----
rf = cvres["RandomForest"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for (mf, md), g in rf.groupby(["param_clf__max_features", rf["param_clf__max_depth"].astype(str)]):
    if md not in ("None", "16"):
        continue
    g = g.sort_values("param_clf__n_estimators")
    axes[0].plot(g.param_clf__n_estimators, g.mean_test_f1_macro, "o-", label=f"mf={mf}, depth={md}")
    axes[1].plot(g.param_clf__n_estimators, g.mean_train_f1_macro - g.mean_test_f1_macro, "o-",
                 label=f"mf={mf}, depth={md}")
axes[0].set_title("RF: CV Macro-F1"); axes[1].set_title("RF: train - CV gap (overfitting)")
for ax in axes:
    ax.set_xlabel("n_estimators"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "q4_rf_behaviour.pdf"); plt.close(fig)

# tree correlation vs max_features (bagging + feature randomisation -> decorrelation)
prep = make_preprocessor(scale=False).fit(X_tr)
A_tr, A_va = prep.transform(X_tr), prep.transform(X_va)
corr_rows = []
for mf in ["sqrt", 0.3, 0.6, 1.0]:
    m = RandomForestClassifier(n_estimators=100, max_features=mf, random_state=SEED, n_jobs=N_JOBS).fit(A_tr, y_tr)
    P = np.array([t.predict_proba(A_va)[:, 1] for t in m.estimators_])
    C = np.corrcoef(P)
    iu = np.triu_indices_from(C, 1)
    single = np.mean([f1_score(y_va, (p >= .5).astype(int), average="macro") for p in P])
    corr_rows.append({"max_features": str(mf), "mean_pairwise_tree_corr": np.nanmean(C[iu]),
                      "mean_single_tree_val_f1": single,
                      "forest_val_f1": f1_score(y_va, m.predict(A_va), average="macro"),
                      "train_f1": f1_score(y_tr, m.predict(A_tr), average="macro")})
save_table(pd.DataFrame(corr_rows), "q4_rf_tree_correlation")

# ------------------------------------------------- (d) boosting curves ----
prep_d = make_preprocessor(scale=False, onehot_dense=True).fit(X_tr)
D_tr, D_va = prep_d.transform(X_tr), prep_d.transform(X_va)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
boost_rows = []
for ax, (bname, make) in zip(axes, [
        ("AdaBoost", lambda lr: AdaBoostClassifier(n_estimators=400, learning_rate=lr, random_state=SEED)),
        ("GradientBoosting", lambda lr: GradientBoostingClassifier(n_estimators=400, learning_rate=lr,
                                                                   max_depth=3, random_state=SEED))]):
    for lr in [0.05, 0.1, 0.3, 1.0]:
        m = make(lr).fit(D_tr, y_tr)
        va = [f1_score(y_va, p, average="macro") for p in m.staged_predict(D_va)]
        tr = [f1_score(y_tr, p, average="macro") for p in m.staged_predict(D_tr)]
        ax.plot(range(1, len(va) + 1), va, label=f"lr={lr} val")
        ax.plot(range(1, len(tr) + 1), tr, ls=":", alpha=.6, label=f"lr={lr} train")
        boost_rows.append({"model": bname, "learning_rate": lr, "best_val_f1": max(va),
                           "best_n_estimators_on_val": int(np.argmax(va)) + 1, "val_f1_at_400": va[-1],
                           "train_f1_at_400": tr[-1]})
    ax.set_title(f"{bname}: Macro-F1 vs n_estimators"); ax.set_xlabel("n_estimators"); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIGS / "q4_boosting_curves.pdf"); plt.close(fig)
save_table(pd.DataFrame(boost_rows), "q4_boosting_curves")

# -------------------------------- (e) comparison on validation + importance ----
ref = joblib.load(MODELS / "q2_LogReg.joblib")
cands = {"LogReg (Q2 reference)": ref, **best}
cmp_rows = []
for name, m in cands.items():
    mm = clone(m)
    with Timer() as t_fit:
        mm.fit(X_tr, y_tr)
    with Timer() as t_pred:
        pred = mm.predict(X_va)
    cmp_rows.append({"model": name, "val_f1_macro": f1_score(y_va, pred, average="macro"),
                     "val_accuracy": accuracy_score(y_va, pred),
                     "train_f1_macro": f1_score(y_tr, mm.predict(X_tr), average="macro"),
                     "train_time_s": t_fit.s, "inference_time_s": t_pred.s,
                     "inference_ms_per_1k": 1000 * t_pred.s / len(X_va) * 1000})
save_table(pd.DataFrame(cmp_rows), "q4_comparison")


def to_original(names):
    out = []
    for n in names:
        n = n.split("__", 1)[1]
        out.append(n if n in ADULT_NUM else max((c for c in ADULT_CAT if n.startswith(c + "_")), key=len))
    return out


imp_rows = []
for name in ["DecisionTree", "RandomForest", "GradientBoosting", "AdaBoost"]:
    m = best[name]
    orig = to_original(m["prep"].get_feature_names_out())
    builtin = pd.Series(m["clf"].feature_importances_, index=orig).groupby(level=0).sum()
    perm = permutation_importance(m, X_va, y_va, scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=4)
    for f in ADULT_NUM + ADULT_CAT:
        imp_rows.append({"model": name, "feature": f, "builtin_impurity": builtin.get(f, 0.0),
                         "perm_mean_drop_f1": perm.importances_mean[list(X_va.columns).index(f)],
                         "perm_std": perm.importances_std[list(X_va.columns).index(f)]})
imp = pd.DataFrame(imp_rows)
imp["builtin_rank"] = imp.groupby("model")["builtin_impurity"].rank(ascending=False)
imp["perm_rank"] = imp.groupby("model")["perm_mean_drop_f1"].rank(ascending=False)
save_table(imp, "q4_importance")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, name in zip(axes, ["RandomForest", "GradientBoosting"]):
    g = imp[imp.model == name].set_index("feature").sort_values("perm_mean_drop_f1")
    yy = np.arange(len(g))
    ax.barh(yy - .2, g.builtin_impurity / g.builtin_impurity.sum(), .4, label="built-in (normalised)")
    ax.barh(yy + .2, g.perm_mean_drop_f1 / max(g.perm_mean_drop_f1.sum(), 1e-12), .4,
            xerr=g.perm_std / max(g.perm_mean_drop_f1.sum(), 1e-12), label="permutation on val (normalised)")
    ax.set_yticks(yy, g.index); ax.set_title(name); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "q4_importance.pdf"); plt.close(fig)

for name, m in best.items():
    joblib.dump(m, MODELS / f"q4_{name}.joblib")
save_json({"small_tree_val_f1": small_val_f1, "n_onehot_features": len(fnames)}, "q4_summary")
print(pd.DataFrame(tune_rows).to_string()); print(pd.DataFrame(cmp_rows).to_string())
print(pd.DataFrame(corr_rows).to_string()); print(pd.DataFrame(boost_rows).to_string())
