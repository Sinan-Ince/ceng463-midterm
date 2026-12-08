"""Shared configuration, data loading, fixed splits and preprocessing for all questions."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
for d in (DATA, TABLES, FIGS):
    d.mkdir(parents=True, exist_ok=True)

ADULT_NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
ADULT_CAT = ["workclass", "education", "marital-status", "occupation", "relationship",
             "race", "sex", "native-country"]
TARGET = "class"
POS = ">50K"


# ----------------------------------------------------------------- Adult ----
def load_adult_raw() -> pd.DataFrame:
    """UCI Adult (OpenML id 1590, 48,842 rows). Cached as CSV after first download."""
    cache = DATA / "adult.csv"
    if not cache.exists():
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=1590, as_frame=True, parser="auto").frame
        df.to_csv(cache, index=False)
    df = pd.read_csv(cache)
    for c in ADULT_CAT + [TARGET]:
        df[c] = df[c].astype("string").str.strip()
    df[TARGET] = df[TARGET].str.replace(".", "", regex=False)  # '>50K.' -> '>50K'
    return df


def adult_xy(df: pd.DataFrame):
    X = df[ADULT_NUM + ADULT_CAT].copy()
    for c in ADULT_CAT:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    y = (df[TARGET] == POS).astype(int).to_numpy()
    return X, y


def adult_splits():
    """Fixed stratified 60/20/20 train/validation/test split, created before any fitting.
    Exact duplicate rows are removed first so that identical records cannot straddle splits."""
    df = load_adult_raw().drop_duplicates().reset_index(drop=True)
    X, y = adult_xy(df)
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp,
                                              random_state=SEED)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def make_preprocessor(scale: bool = True, onehot_dense: bool = False) -> ColumnTransformer:
    """Numeric: median imputation (+ optional standardisation).
    Categorical: 'missing' constant imputation + one-hot with handle_unknown='ignore'.
    Fitted only inside a Pipeline, i.e. only on the training data / training fold."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                 sparse_output=not onehot_dense)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), ADULT_NUM), ("cat", cat, ADULT_CAT)])


# ------------------------------------------------------------ California ----
def load_california() -> pd.DataFrame:
    cache = DATA / "california.csv"
    if not cache.exists():
        from sklearn.datasets import fetch_california_housing
        cal = fetch_california_housing(as_frame=True)
        cal.frame.to_csv(cache, index=False)
    return pd.read_csv(cache)


# ---------------------------------------------------------------- utils ----
def save_table(df: pd.DataFrame, name: str, floatfmt: str = "%.4f", index: bool = False):
    df.to_csv(TABLES / f"{name}.csv", index=index)
    df.to_latex(TABLES / f"{name}.tex", index=index, float_format=lambda v: floatfmt % v,
                escape=True)
    return df


def save_json(obj, name: str):
    (TABLES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
