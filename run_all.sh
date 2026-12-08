#!/usr/bin/env bash
# Reproduces every table/figure in results/ (about 15-25 min on an 8-core laptop, CPU only).
set -euo pipefail
cd "$(dirname "$0")/src"
for s in env_info q1_data_leakage protocol_diagram q2_classifiers q3_regression q4_trees_ensembles q5_selection format_tables; do
  echo "=== $s ==="; python "$s.py"
done
