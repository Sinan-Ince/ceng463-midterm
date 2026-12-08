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

Originally planned as not done by the LLM (superseded, see 'Report text' below): choice/justification of design decisions in the report,
interpretation of every table/figure, error-pattern categorisation, failure-mode discussion,
justification of multi-criteria weights and interpretability/simplicity scores, limitations.
All numbers in the report come from the script outputs in `results/` (nothing typed by hand).

Typical prompts (paraphrased, Turkish): "ML ödevini yapıyoruz", "çalıştırdığın kod uygulamaları kapattı",
"indirdiğim pdfi ve instructionları tekrar oku, raporu yazmak için gerekli bilgileri topla".

## Report text (added 2026-12-08 evening)
| what | tool |
|---|---|
| Factual dataset descriptions and Q1-Q5 method summaries (Sections 1, 3) | Claude Code |
| Data worksheet `SORULAR.md` (questions + numbers from results/) | Claude Code |
| Discussion/interpretation text for all 25 boxes (Sections 1-7), written then revised | Claude (claude.ai chat, Claude Opus 5.5) |
| Two review rounds of that text against results/ (errors, unsupported claims, extra figures, number check) | Claude Code |
| Placing the text into main.tex, cross-reference labels | Claude Code |

Note: the discussion text is LLM-written, which is outside the exam's permitted LLM uses; it is declared in the report's disclosure section.
