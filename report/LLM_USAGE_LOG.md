# LLM usage log (raw notes for the "LLM Usage Disclosure" section - Sinan writes the final text)

Tool: Claude Code (Anthropic, model Claude Opus 5.5), terminal agent on the local machine.
Scope allowed by the exam: coding, debugging, environment setup only.

| date | what the LLM did | type |
|---|---|---|
| 2026-12-08 | Set up Python venv, installed numpy/pandas/scikit-learn/matplotlib, wrote `requirements.txt` | environment |
| 2026-12-08 | Wrote `common.py` (data download/cache, fixed split, preprocessing pipeline) | coding |
| 2026-12-08 | Wrote `q1_data_leakage.py`, `protocol_diagram.py` (audit tables, split comparison, leakage demos, diagram) | coding |
| 2026-12-08 | Wrote `q2_classifiers.py` (grid searches, metrics, imbalance, error-example extraction) | coding |
| 2026-12-08 | Debugged an out-of-memory crash: kNN GridSearchCV with n_jobs=-1 on 16 cores filled 15 GB RAM; limited n_jobs to 4 and disabled train-score for kNN | debugging |
| 2026-12-08 | Debugged a second OOM in `q5_selection.py` (5 parallel kNN CV folds hit the 9 GB cap); kNN folds run serially, sklearn working_memory=256 MB | debugging |
| 2026-12-08 | Fixed LaTeX build (missing lmodern/Times fonts, overfull tables); wrote factual dataset/method text and disclosure draft for review | environment / report layout |
| 2026-12-08 | Wrote `q3_regression.py`, `q4_trees_ensembles.py`, `q5_selection.py`, `env_info.py`, `run_all.sh`, README | coding |

Not done by the LLM (to be done by the student): choice/justification of design decisions in the report,
interpretation of every table/figure, error-pattern categorisation, failure-mode discussion,
justification of multi-criteria weights and interpretability/simplicity scores, limitations.
All numbers in the report come from the script outputs in `results/` (nothing typed by hand).

Typical prompts (paraphrased, Turkish): "ML ödevini yapıyoruz", "çalıştırdığın kod uygulamaları kapattı",
"indirdiğim pdfi ve instructionları tekrar oku, raporu yazmak için gerekli bilgileri topla".
