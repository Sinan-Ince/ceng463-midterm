"""Q3 - Numerical regression on California Housing: audit, Dummy/OLS/Ridge/Lasso/Tree/RF,
complexity curves, regularisation paths, metrics, residual analysis."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import FIGS, SEED, Timer, load_california, save_json, save_table

TARGET = "MedHouseVal"  # median house value of a block group, in units of USD 100,000
df_raw = load_california()

# ------------------------------------------------------------------ (a) audit ----
FEATS = [c for c in df_raw.columns if c != TARGET]
audit = pd.DataFrame({
    "feature": df_raw.columns,
    "dtype": [str(t) for t in df_raw.dtypes],
    "n_missing": df_raw.isna().sum().values,
    "min": df_raw.min().values, "median": df_raw.median().values, "max": df_raw.max().values,
    "mean": df_raw.mean().values, "std": df_raw.std().values,
    "skew": df_raw.skew().values,
})
q1, q3 = df_raw.quantile(.25), df_raw.quantile(.75)
iqr = q3 - q1
audit["n_outliers_3IQR"] = [int(((df_raw[c] < q1[c] - 3 * iqr[c]) | (df_raw[c] > q3[c] + 3 * iqr[c])).sum())
                            for c in df_raw.columns]
save_table(audit, "q3_audit", floatfmt="%.3f")

corr = df_raw.corr()
save_table(corr.round(3).reset_index(names="feature"), "q3_corr", floatfmt="%.3f")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATS) for b in FEATS[i + 1:]]
high_corr = sorted(pairs, key=lambda p: -abs(p[2]))[:5]
target_cap = float(df_raw[TARGET].max())
n_capped = int((df_raw[TARGET] >= target_cap - 1e-6).sum())

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(df_raw[TARGET], bins=60)
axes[0].set_xlabel("MedHouseVal (USD 100k)"); axes[0].set_title("Target distribution")
im = axes[1].imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
axes[1].set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
axes[1].set_yticks(range(len(corr)), corr.columns, fontsize=7)
axes[1].set_title("Pearson correlation"); fig.colorbar(im, ax=axes[1])
axes[2].scatter(df_raw["AveRooms"], df_raw["AveBedrms"], s=2, alpha=.3)
axes[2].set_xscale("log"); axes[2].set_yscale("log")
axes[2].set_xlabel("AveRooms"); axes[2].set_ylabel("AveBedrms"); axes[2].set_title("Correlated pair")
fig.tight_layout(); fig.savefig(FIGS / "q3_audit.pdf"); plt.close(fig)

# --------------------------------------------- fixed 60/20/20 split (seed 42) ----
df = df_raw.drop_duplicates().reset_index(drop=True)
X, y = df[FEATS], df[TARGET].to_numpy()
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED)
cv = KFold(5, shuffle=True, random_state=SEED)
split_info = {"n_rows": len(df), "n_duplicates_removed": len(df_raw) - len(df),
              "train": len(X_tr), "val": len(X_va), "test": len(X_te),
              "target_mean_train": float(y_tr.mean()), "target_mean_val": float(y_va.mean()),
              "target_mean_test": float(y_te.mean())}


def scaled(model):
    """Scaling is fitted inside the pipeline -> only on training rows / training folds."""
    return Pipeline([("scale", StandardScaler()), ("reg", model)])


# ------------------------------------------- (d) tune Ridge / Lasso by 5-fold CV ----
ALPHAS_RIDGE = np.logspace(-3, 4, 29)
ALPHAS_LASSO = np.logspace(-4, 0.5, 28)
gs_ridge = GridSearchCV(scaled(Ridge()), {"reg__alpha": ALPHAS_RIDGE}, cv=cv,
                        scoring="neg_root_mean_squared_error", n_jobs=4).fit(X_tr, y_tr)
gs_lasso = GridSearchCV(scaled(Lasso(max_iter=50000)), {"reg__alpha": ALPHAS_LASSO}, cv=cv,
                        scoring="neg_root_mean_squared_error", n_jobs=4).fit(X_tr, y_tr)
# tree / forest complexity tuned the same way
gs_tree = GridSearchCV(DecisionTreeRegressor(random_state=SEED),
                       {"max_depth": [4, 6, 8, 10, 12, 15], "min_samples_leaf": [1, 5, 20, 50]},
                       cv=cv, scoring="neg_root_mean_squared_error", n_jobs=4).fit(X_tr, y_tr)
gs_rf = GridSearchCV(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
                     {"max_depth": [10, 20, None], "max_features": [0.33, 1.0], "min_samples_leaf": [1, 5]},
                     cv=cv, scoring="neg_root_mean_squared_error", n_jobs=4).fit(X_tr, y_tr)
tune_rows = []
for name, gs in [("Ridge", gs_ridge), ("Lasso", gs_lasso), ("DecisionTree", gs_tree), ("RandomForest", gs_rf)]:
    tune_rows.append({"model": name, "best_params": str(gs.best_params_), "cv_rmse": -gs.best_score_,
                      "cv_rmse_std": gs.cv_results_["std_test_score"][gs.best_index_]})
cv_curve = pd.DataFrame({"alpha": ALPHAS_RIDGE, "ridge_cv_rmse": -gs_ridge.cv_results_["mean_test_score"]})
cv_curve_l = pd.DataFrame({"alpha": ALPHAS_LASSO, "lasso_cv_rmse": -gs_lasso.cv_results_["mean_test_score"]})

# ------------------------------------------------- (b)+(e) fit & evaluate on val ----
models = {
    "Dummy (mean)": DummyRegressor(strategy="mean"),
    "OLS": scaled(LinearRegression()),
    "Ridge": gs_ridge.best_estimator_,
    "Lasso": gs_lasso.best_estimator_,
    "DecisionTree": gs_tree.best_estimator_,
    "RandomForest": gs_rf.best_estimator_,
}
for name in ["Dummy (mean)", "OLS"]:
    s = []
    for tr_i, va_i in cv.split(X_tr):
        m = clone(models[name]).fit(X_tr.iloc[tr_i], y_tr[tr_i])
        s.append(np.sqrt(mean_squared_error(y_tr[va_i], m.predict(X_tr.iloc[va_i]))))
    tune_rows.insert(0 if name.startswith("Dummy") else 1,
                     {"model": name, "best_params": "-", "cv_rmse": np.mean(s), "cv_rmse_std": np.std(s)})
save_table(pd.DataFrame(tune_rows), "q3_tuning")

metric_rows, preds = [], {}
for name, m in models.items():
    with Timer() as t:
        m.fit(X_tr, y_tr)
    p_tr, p_va = m.predict(X_tr), m.predict(X_va)
    preds[name] = p_va
    metric_rows.append({
        "model": name,
        "train_MAE": mean_absolute_error(y_tr, p_tr), "train_RMSE": np.sqrt(mean_squared_error(y_tr, p_tr)),
        "train_R2": r2_score(y_tr, p_tr),
        "val_MAE": mean_absolute_error(y_va, p_va), "val_RMSE": np.sqrt(mean_squared_error(y_va, p_va)),
        "val_R2": r2_score(y_va, p_va),
        "val_MAE_USD": mean_absolute_error(y_va, p_va) * 1e5,
        "fit_time_s": t.s})
metrics = pd.DataFrame(metric_rows)
save_table(metrics, "q3_val_metrics")

# coefficients: OLS vs tuned Ridge vs tuned Lasso (standardised features)
coef = pd.DataFrame({"feature": FEATS,
                     "OLS": models["OLS"]["reg"].coef_,
                     "Ridge": models["Ridge"]["reg"].coef_,
                     "Lasso": models["Lasso"]["reg"].coef_})
save_table(coef, "q3_coefficients")

# regularisation paths (fit on full training split, standardised)
sc = StandardScaler().fit(X_tr)
Z_tr = sc.transform(X_tr)
path_r = np.array([Ridge(alpha=a).fit(Z_tr, y_tr).coef_ for a in ALPHAS_RIDGE])
path_l = np.array([Lasso(alpha=a, max_iter=50000).fit(Z_tr, y_tr).coef_ for a in ALPHAS_LASSO])
nonzero_l = (np.abs(path_l) > 1e-10).sum(axis=1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for j, f in enumerate(FEATS):
    axes[0].plot(ALPHAS_RIDGE, path_r[:, j], label=f)
    axes[1].plot(ALPHAS_LASSO, path_l[:, j], label=f)
for ax, title, best_a in [(axes[0], "Ridge path", gs_ridge.best_params_["reg__alpha"]),
                          (axes[1], "Lasso path", gs_lasso.best_params_["reg__alpha"])]:
    ax.set_xscale("log"); ax.axvline(best_a, c="k", ls="--"); ax.set_title(title)
    ax.set_xlabel("alpha"); ax.set_ylabel("coefficient (standardised)")
axes[1].legend(fontsize=7)
axes[2].plot(cv_curve.alpha, cv_curve.ridge_cv_rmse, label="Ridge")
axes[2].plot(cv_curve_l.alpha, cv_curve_l.lasso_cv_rmse, label="Lasso")
axes[2].set_xscale("log"); axes[2].set_xlabel("alpha"); axes[2].set_ylabel("5-fold CV RMSE")
axes[2].legend(); axes[2].set_title("CV error vs regularisation")
fig.tight_layout(); fig.savefig(FIGS / "q3_regularisation.pdf"); plt.close(fig)
save_table(pd.DataFrame({"alpha": ALPHAS_LASSO, "n_nonzero": nonzero_l}), "q3_lasso_sparsity")

# correlated-predictor experiment: coefficient stability of AveRooms/AveBedrms over bootstrap
rng = np.random.default_rng(SEED)
stab = []
for b in range(50):
    idx = rng.integers(0, len(Z_tr), len(Z_tr))
    for name, est in [("OLS", LinearRegression()), ("Ridge", Ridge(alpha=gs_ridge.best_params_["reg__alpha"])),
                      ("Lasso", Lasso(alpha=gs_lasso.best_params_["reg__alpha"], max_iter=50000))]:
        c = est.fit(Z_tr[idx], y_tr[idx]).coef_
        stab.append({"model": name, "AveRooms": c[FEATS.index("AveRooms")],
                     "AveBedrms": c[FEATS.index("AveBedrms")]})
stab = pd.DataFrame(stab).groupby("model").agg(["mean", "std"])
stab.columns = ["_".join(c) for c in stab.columns]
save_table(stab.reset_index(), "q3_corr_coef_stability")

# ---------------------------------------------------- (c) complexity curves ----
depths = list(range(1, 21))
tr_c, va_c = [], []
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=SEED).fit(X_tr, y_tr)
    tr_c.append(np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))))
    va_c.append(np.sqrt(mean_squared_error(y_va, m.predict(X_va))))
degrees = [1, 2, 3, 4]
tr_p, va_p = [], []
for d in degrees:
    m = Pipeline([("scale", StandardScaler()), ("poly", PolynomialFeatures(d, include_bias=False)),
                  ("scale2", StandardScaler()), ("reg", LinearRegression())]).fit(X_tr, y_tr)
    tr_p.append(np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))))
    va_p.append(np.sqrt(mean_squared_error(y_va, m.predict(X_va))))
fracs = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
lc = []
for f in fracs:
    n = int(f * len(X_tr))
    for name, est in [("Ridge", gs_ridge.best_estimator_), ("RandomForest", gs_rf.best_estimator_)]:
        m = clone(est).fit(X_tr.iloc[:n], y_tr[:n])
        lc.append({"model": name, "n_train": n,
                   "train_RMSE": np.sqrt(mean_squared_error(y_tr[:n], m.predict(X_tr.iloc[:n]))),
                   "val_RMSE": np.sqrt(mean_squared_error(y_va, m.predict(X_va)))})
lc = pd.DataFrame(lc)
save_table(pd.DataFrame({"max_depth": depths, "train_RMSE": tr_c, "val_RMSE": va_c}), "q3_tree_depth_curve")
save_table(pd.DataFrame({"poly_degree": degrees, "train_RMSE": tr_p, "val_RMSE": va_p}), "q3_poly_curve")
save_table(lc, "q3_learning_curve")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(depths, tr_c, "o-", label="train"); axes[0].plot(depths, va_c, "o-", label="validation")
axes[0].set_xlabel("tree max_depth"); axes[0].set_ylabel("RMSE (USD 100k)"); axes[0].legend()
axes[0].set_title("Decision-tree complexity curve")
axes[1].plot(degrees, tr_p, "o-", label="train"); axes[1].plot(degrees, va_p, "o-", label="validation")
axes[1].set_xlabel("polynomial degree (OLS)"); axes[1].set_yscale("log"); axes[1].legend()
axes[1].set_title("Polynomial complexity curve")
for name, g in lc.groupby("model"):
    axes[2].plot(g.n_train, g.train_RMSE, "o--", label=f"{name} train")
    axes[2].plot(g.n_train, g.val_RMSE, "o-", label=f"{name} val")
axes[2].set_xlabel("training rows"); axes[2].set_title("Learning curves"); axes[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "q3_complexity.pdf"); plt.close(fig)

# --------------------------------------------- (e) residual diagnostics ----
best_name = metrics.set_index("model").drop("Dummy (mean)")["val_RMSE"].idxmin()
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for col, name in enumerate(["Ridge", best_name]):
    p = preds[name]
    axes[0, col].scatter(y_va, p, s=3, alpha=.3)
    axes[0, col].plot([0, 5.2], [0, 5.2], "k--")
    axes[0, col].set_xlabel("actual (USD 100k)"); axes[0, col].set_ylabel("predicted")
    axes[0, col].set_title(f"{name}: predicted vs actual")
    axes[1, col].scatter(p, y_va - p, s=3, alpha=.3)
    axes[1, col].axhline(0, c="k", ls="--")
    axes[1, col].set_xlabel("predicted"); axes[1, col].set_ylabel("residual (actual - predicted)")
    axes[1, col].set_title(f"{name}: residuals vs predicted")
fig.tight_layout(); fig.savefig(FIGS / "q3_residuals.pdf"); plt.close(fig)

res = X_va.copy()
res["actual"] = y_va
for name in ["Ridge", best_name]:
    res[f"pred_{name}"] = preds[name]
res["residual"] = res["actual"] - res[f"pred_{best_name}"]
res["abs_res"] = res["residual"].abs()
res["target_capped"] = res["actual"] >= target_cap - 1e-6
top = res.nlargest(10, "abs_res").drop(columns="abs_res")
save_table(top.reset_index(names="val_row"), "q3_large_residuals", floatfmt="%.3f")
cap_stats = res.groupby("target_capped").agg(n=("residual", "size"), mean_residual=("residual", "mean"),
                                              mean_abs_residual=("abs_res", "mean"))
save_table(cap_stats.reset_index(), "q3_residual_by_cap", floatfmt="%.3f")

save_json({"split": split_info, "target_cap": target_cap, "n_target_capped": n_capped,
           "top_corr_pairs": [[a, b, round(float(c), 3)] for a, b, c in high_corr],
           "best_alpha_ridge": gs_ridge.best_params_["reg__alpha"],
           "best_alpha_lasso": gs_lasso.best_params_["reg__alpha"],
           "lasso_nonzero_at_best": int((np.abs(models["Lasso"]["reg"].coef_) > 1e-10).sum()),
           "best_val_model": best_name}, "q3_summary")
print(pd.DataFrame(tune_rows).to_string()); print(metrics.to_string()); print(coef.to_string())
