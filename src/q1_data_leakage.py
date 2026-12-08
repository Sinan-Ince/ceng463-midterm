"""Q1 - Data audit, split comparison, leakage-safe pipeline and controlled leakage demonstration."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (ADULT_CAT, ADULT_NUM, FIGS, SEED, TARGET, adult_splits, adult_xy,
                    load_adult_raw, make_preprocessor, save_json, save_table)

rng = np.random.default_rng(SEED)
raw = load_adult_raw()
summary = {}

# ------------------------------------------------------------- (a) audit ----
summary["n_rows_raw"] = len(raw)
summary["n_exact_duplicates"] = int(raw.duplicated().sum())
X_all, y_all = adult_xy(raw)
summary["n_duplicate_features_conflicting_label"] = int(
    X_all.assign(y=y_all).groupby(list(X_all.columns), dropna=False)["y"].nunique().gt(1).sum())
summary["class_counts"] = raw[TARGET].value_counts().to_dict()
summary["class_share_pos"] = float((raw[TARGET] == ">50K").mean())

rows = []
for c in ADULT_NUM + ADULT_CAT:
    s = raw[c]
    r = {"feature": c, "type": "numeric" if c in ADULT_NUM else "categorical",
         "missing": int(s.isna().sum()), "missing_pct": 100 * s.isna().mean(),
         "n_unique": int(s.nunique())}
    if c in ADULT_NUM:
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        r.update(min=s.min(), median=s.median(), max=s.max(),
                 zeros_pct=100 * (s == 0).mean(),
                 iqr_outliers=int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()))
    else:
        vc = s.value_counts(normalize=True)
        r.update(top=vc.index[0], top_pct=100 * vc.iloc[0], rare_levels_lt10=int((s.value_counts() < 10).sum()))
    rows.append(r)
audit = pd.DataFrame(rows)
save_table(audit, "q1_audit", floatfmt="%.2f")

# specific anomalies / problematic predictors
summary["capital_gain_99999"] = int((raw["capital-gain"] == 99999).sum())
summary["hours_per_week_99"] = int((raw["hours-per-week"] == 99).sum())
summary["age_90"] = int((raw["age"] == 90).sum())
edu_map = raw.groupby("education")["education-num"].nunique()
summary["education_vs_educationnum_one_to_one"] = bool((edu_map == 1).all())
summary["corr_numeric"] = raw[ADULT_NUM].corr().round(3).to_dict()
# positive rate per category for sensitive / high-cardinality predictors
for c in ["sex", "race", "relationship", "marital-status"]:
    t = raw.groupby(c)[TARGET].apply(lambda s: (s == ">50K").mean()).rename("pos_rate")
    t = pd.concat([raw[c].value_counts().rename("n"), t], axis=1).reset_index()
    save_table(t, f"q1_posrate_{c}", floatfmt="%.3f")

# ------------------------------------------- (b) stratified vs random ----
def deviation(strat: bool, n_sub=None, reps=200):
    out = []
    X, y = adult_xy(raw.drop_duplicates())
    for r in range(reps):
        idx = np.arange(len(y))
        if n_sub:
            idx = rng.choice(idx, n_sub, replace=False)
        yy = y[idx]
        tmp, te = train_test_split(idx, test_size=.2, random_state=r, stratify=yy if strat else None)
        tr, va = train_test_split(tmp, test_size=.25, random_state=r,
                                  stratify=y[tmp] if strat else None)
        p = yy.mean()
        out.append({"train": abs(y[tr].mean() - p), "val": abs(y[va].mean() - p),
                    "test": abs(y[te].mean() - p)})
    return pd.DataFrame(out) * 100  # percentage points


split_rows = []
dev_store = {}
for n_sub in [None, 500, 100]:
    for strat in [True, False]:
        d = deviation(strat, n_sub)
        dev_store[(n_sub, strat)] = d
        for part in ["train", "val", "test"]:
            split_rows.append({"sample_size": n_sub or "full (48,790)",
                               "sampling": "stratified" if strat else "random", "partition": part,
                               "mean_abs_dev_pp": d[part].mean(), "max_abs_dev_pp": d[part].max()})
split_cmp = pd.DataFrame(split_rows)
save_table(split_cmp, "q1_split_deviation", floatfmt="%.3f")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
for ax, n_sub in zip(axes, [None, 500, 100]):
    data = [dev_store[(n_sub, True)]["test"], dev_store[(n_sub, False)]["test"]]
    ax.boxplot(data, tick_labels=["stratified", "random"])
    ax.set_title(f"n = {n_sub or '48,790'} (200 seeds)")
    ax.set_ylabel("|test pos. rate - overall| (pp)")
fig.tight_layout()
fig.savefig(FIGS / "q1_split_deviation.pdf")
plt.close(fig)

# fixed split actually used in all classification questions
X_tr, X_va, X_te, y_tr, y_va, y_te = adult_splits()
summary["fixed_split_sizes"] = {"train": len(y_tr), "val": len(y_va), "test": len(y_te)}
summary["fixed_split_pos_rate"] = {"train": y_tr.mean(), "val": y_va.mean(), "test": y_te.mean()}
summary["unseen_categories_in_val"] = {
    c: sorted(set(X_va[c].dropna()) - set(X_tr[c].dropna())) for c in ADULT_CAT}

# ------------------------------------------- (c) valid pipeline (CV) ----
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = {"f1_macro": "f1_macro", "roc_auc": "roc_auc"}


def lr():
    return LogisticRegression(max_iter=2000, random_state=SEED)


valid = Pipeline([("prep", make_preprocessor()), ("clf", lr())])
cvv = cross_validate(valid, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
valid.fit(X_tr, y_tr)
summary["valid_pipeline_lr"] = {
    "cv_f1_macro": cvv["test_f1_macro"].mean(), "cv_roc_auc": cvv["test_roc_auc"].mean(),
    "val_f1_macro": f1_score(y_va, valid.predict(X_va), average="macro"),
    "val_roc_auc": roc_auc_score(y_va, valid.predict_proba(X_va)[:, 1])}

# --------------------------------- (d) controlled leakage demonstration ----
# All three INVALID procedures below are deliberately wrong and are used ONLY to show the problem.
leak_rows = []


def add_row(name, validity, cv_scores, val_f1, val_auc):
    leak_rows.append({"procedure": name, "validity": validity,
                      "cv_f1_macro": np.mean(cv_scores["f1"]), "cv_f1_std": np.std(cv_scores["f1"]),
                      "cv_roc_auc": np.mean(cv_scores["auc"]),
                      "val_f1_macro": val_f1, "val_roc_auc": val_auc})


# D1: feature selection on all rows. 2,000-row training subsample + 1,000 pure-noise columns.
n_sub, n_noise, k = 2000, 1000, 20
sub = rng.choice(len(y_tr), n_sub, replace=False)
pre = make_preprocessor(onehot_dense=True).fit(X_tr.iloc[sub])
A_tr = np.hstack([pre.transform(X_tr.iloc[sub]), rng.normal(size=(n_sub, n_noise))])
A_va = np.hstack([pre.transform(X_va), rng.normal(size=(len(y_va), n_noise))])
ys = y_tr[sub]

# INVALID: SelectKBest fitted on all 2,000 rows (incl. every CV validation fold) before CV
sel_all = SelectKBest(f_classif, k=k).fit(A_tr, ys)
A_sel = sel_all.transform(A_tr)
sc = {"f1": [], "auc": []}
for tr_i, te_i in cv.split(A_sel, ys):
    m = Pipeline([("sc", StandardScaler()), ("clf", lr())]).fit(A_sel[tr_i], ys[tr_i])
    sc["f1"].append(f1_score(ys[te_i], m.predict(A_sel[te_i]), average="macro"))
    sc["auc"].append(roc_auc_score(ys[te_i], m.predict_proba(A_sel[te_i])[:, 1]))
m = Pipeline([("sc", StandardScaler()), ("clf", lr())]).fit(A_sel, ys)
add_row("D1 feature selection on all rows (+1000 noise cols, n=2000)", "INVALID", sc,
        f1_score(y_va, m.predict(sel_all.transform(A_va)), average="macro"),
        roc_auc_score(y_va, m.predict_proba(sel_all.transform(A_va))[:, 1]))
summary["D1_noise_features_selected_invalid"] = int((sel_all.get_support()[-n_noise:]).sum())

# VALID: selection inside the pipeline (refit on each training fold)
pipe = Pipeline([("sel", SelectKBest(f_classif, k=k)), ("sc", StandardScaler()), ("clf", lr())])
r = cross_validate(pipe, A_tr, ys, cv=cv, scoring=scoring)
pipe.fit(A_tr, ys)
add_row("D1 feature selection inside CV pipeline", "valid",
        {"f1": r["test_f1_macro"], "auc": r["test_roc_auc"]},
        f1_score(y_va, pipe.predict(A_va), average="macro"),
        roc_auc_score(y_va, pipe.predict_proba(A_va)[:, 1]))
summary["D1_noise_features_selected_valid_final"] = int(
    (pipe.named_steps["sel"].get_support()[-n_noise:]).sum())

# D1b: same with ONLY noise columns (labels cannot be predicted at all; expected AUC = 0.5)
N_tr = rng.normal(size=(n_sub, 5000))
N_va = rng.normal(size=(len(y_va), 5000))
sel_all = SelectKBest(f_classif, k=k).fit(N_tr, ys)
N_sel = sel_all.transform(N_tr)
sc = {"f1": [], "auc": []}
for tr_i, te_i in cv.split(N_sel, ys):
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(N_sel[tr_i], ys[tr_i])
    sc["f1"].append(f1_score(ys[te_i], m.predict(N_sel[te_i]), average="macro"))
    sc["auc"].append(roc_auc_score(ys[te_i], m.predict_proba(N_sel[te_i])[:, 1]))
m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(N_sel, ys)
add_row("D1b noise-only: selection on all rows (5000 noise cols)", "INVALID", sc,
        f1_score(y_va, m.predict(sel_all.transform(N_va)), average="macro"),
        roc_auc_score(y_va, m.predict_proba(sel_all.transform(N_va))[:, 1]))
pipe = Pipeline([("sel", SelectKBest(f_classif, k=k)),
                 ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
r = cross_validate(pipe, N_tr, ys, cv=cv, scoring=scoring)
pipe.fit(N_tr, ys)
add_row("D1b noise-only: selection inside CV pipeline", "valid",
        {"f1": r["test_f1_macro"], "auc": r["test_roc_auc"]},
        f1_score(y_va, pipe.predict(N_va), average="macro"),
        roc_auc_score(y_va, pipe.predict_proba(N_va)[:, 1]))

# D2: target-derived feature. Target-mean encoding of a high-cardinality key
# (age x occupation x education x hours-per-week), computed WITH the rows' own labels.
def key(X):
    return (X["age"].astype(str) + "|" + X["occupation"].astype(str) + "|" +
            X["education"].astype(str) + "|" + X["hours-per-week"].astype(str))


K_tr, K_va = key(X_tr).to_numpy(), key(X_va).to_numpy()
summary["D2_key_unique_train"] = int(pd.Series(K_tr).nunique())
prior = y_tr.mean()


def te_fit(keys, y, smooth=1.0):
    s = pd.DataFrame({"k": keys, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    return ((s["sum"] + smooth * prior) / (s["count"] + smooth)).to_dict()


def te_apply(mapping, keys):
    return np.array([mapping.get(k, prior) for k in keys])


pre = make_preprocessor()
P_tr = pre.fit(X_tr).transform(X_tr)
P_va = pre.transform(X_va)
from scipy.sparse import hstack, csr_matrix  # noqa: E402

for name, validity, leak in [("D2 target encoding fitted on all training rows before CV", "INVALID", True),
                             ("D2 target encoding fitted inside each training fold", "valid", False)]:
    sc = {"f1": [], "auc": []}
    full_map = te_fit(K_tr, y_tr)
    for tr_i, te_i in cv.split(P_tr, y_tr):
        mp = full_map if leak else te_fit(K_tr[tr_i], y_tr[tr_i])
        f_tr = te_apply(mp, K_tr[tr_i])[:, None]
        f_te = te_apply(mp, K_tr[te_i])[:, None]
        m = lr().fit(hstack([P_tr[tr_i], csr_matrix(f_tr)]).tocsr(), y_tr[tr_i])
        Z = hstack([P_tr[te_i], csr_matrix(f_te)]).tocsr()
        sc["f1"].append(f1_score(y_tr[te_i], m.predict(Z), average="macro"))
        sc["auc"].append(roc_auc_score(y_tr[te_i], m.predict_proba(Z)[:, 1]))
    # model for the validation set: encoding learned from training labels only (in both cases the
    # validation labels are never used, so this is the honest out-of-sample number)
    m = lr().fit(hstack([P_tr, csr_matrix(te_apply(full_map, K_tr)[:, None])]).tocsr(), y_tr)
    Zv = hstack([P_va, csr_matrix(te_apply(full_map, K_va)[:, None])]).tocsr()
    add_row(name, validity, sc, f1_score(y_va, m.predict(Zv), average="macro"),
            roc_auc_score(y_va, m.predict_proba(Zv)[:, 1]))

# D3: scaling + imputation fitted on train+validation (mild leakage, LR on full features)
sc = {"f1": [], "auc": []}
pre_all = make_preprocessor().fit(pd.concat([X_tr, X_va]))
Q_tr = pre_all.transform(X_tr)
for tr_i, te_i in cv.split(Q_tr, y_tr):
    m = lr().fit(Q_tr[tr_i], y_tr[tr_i])
    sc["f1"].append(f1_score(y_tr[te_i], m.predict(Q_tr[te_i]), average="macro"))
    sc["auc"].append(roc_auc_score(y_tr[te_i], m.predict_proba(Q_tr[te_i])[:, 1]))
m = lr().fit(Q_tr, y_tr)
Qv = pre_all.transform(X_va)
add_row("D3 imputer/scaler/encoder fitted on train+validation", "INVALID", sc,
        f1_score(y_va, m.predict(Qv), average="macro"), roc_auc_score(y_va, m.predict_proba(Qv)[:, 1]))
add_row("D3 preprocessing inside pipeline (reference)", "valid",
        {"f1": cvv["test_f1_macro"], "auc": cvv["test_roc_auc"]},
        summary["valid_pipeline_lr"]["val_f1_macro"], summary["valid_pipeline_lr"]["val_roc_auc"])

leak = pd.DataFrame(leak_rows)
leak["cv_minus_val_f1"] = leak["cv_f1_macro"] - leak["val_f1_macro"]
save_table(leak, "q1_leakage", floatfmt="%.4f")

fig, ax = plt.subplots(figsize=(9, 4))
xx = np.arange(len(leak))
ax.bar(xx - .2, leak["cv_f1_macro"], .4, label="5-fold CV Macro-F1 (what the procedure reports)")
ax.bar(xx + .2, leak["val_f1_macro"], .4, label="Held-out validation Macro-F1")
ax.set_xticks(xx, [f"{p.split()[0]}\n{v}" for p, v in zip(leak["procedure"], leak["validity"])])
ax.set_ylim(0.3, 1.0)
ax.legend(loc="upper left", fontsize=8)
ax.set_ylabel("Macro-F1")
fig.tight_layout()
fig.savefig(FIGS / "q1_leakage.pdf")
plt.close(fig)

save_json(summary, "q1_summary")
print(audit.to_string())
print(split_cmp.to_string())
print(leak.to_string())
print({k: v for k, v in summary.items() if k != "corr_numeric"})
