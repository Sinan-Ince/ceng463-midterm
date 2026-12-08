# CENG463 Take-Home Midterm - reproducible code

## Setup
Tested with Python 3.14.9 on Arch Linux (CPU only). Package versions are pinned in `requirements.txt`.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # or run src/<script>.py one by one, in the order below
```
Datasets are downloaded on first run and cached in `data/`:
UCI Adult (OpenML id 1590, classification, Q1/Q2/Q4/Q5) and California Housing
(`sklearn.datasets.fetch_california_housing`, regression, Q3).

## Scripts (run in this order; Q5 loads the tuned models saved by Q2 and Q4)
| script | question | outputs |
|---|---|---|
| `src/common.py` | shared seed (42), fixed 60/20/20 stratified split, preprocessing | - |
| `src/env_info.py` | hardware/software summary | `results/tables/environment.json` |
| `src/q1_data_leakage.py` | Q1 audit, split comparison, leakage demos | `q1_*` |
| `src/protocol_diagram.py` | Q1(e) protocol diagram | `figures/q1_protocol.pdf` |
| `src/q2_classifiers.py` | Q2 Dummy/LogReg/NB/kNN | `q2_*`, `models/q2_*.joblib` |
| `src/q3_regression.py` | Q3 regression | `q3_*` |
| `src/q4_trees_ensembles.py` | Q4 DT/RF/AdaBoost/GB | `q4_*`, `models/q4_*.joblib` |
| `src/q5_selection.py` | Q5 CV, robustness, bootstrap, multi-criteria, final test | `q5_*` |

Every table is saved as both `.csv` and `.tex` in `results/tables/`; figures are PDFs in `results/figures/`.

## Protocol
* Split once (seed 42) before any fitting: train 29,274 / validation 9,758 / test 9,758 (Adult, after removing 52 exact duplicates).
* All imputation/scaling/encoding/selection is inside sklearn `Pipeline`s -> fitted on training folds only.
* Hyper-parameters chosen by 5-fold stratified CV Macro-F1 on the training split.
* The test split is used once, in `q5_selection.py`, after the selection rule is written to `results/tables/q5_frozen_rule.json`.

## Note on memory
k-NN and tree searches use bounded parallelism (`n_jobs` 4-6) and the k-NN CV folds in Q5 run serially. With `n_jobs=-1` on 16 cores the k-NN grid exhausted 15 GB RAM.
