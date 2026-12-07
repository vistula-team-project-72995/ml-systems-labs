#!/usr/bin/env bash
# Reproduce every result of Lab 7. Run from the repo root with the project environment active:
#   conda activate mlsys && bash lab07/run_all.sh
# The first run downloads Fashion-MNIST (if lab06 did not already) into <repo>/data. Expect roughly 30-60 minutes.
set -euo pipefail
cd "$(dirname "$0")/src"
R=../results
rm -rf $R/checkpoints; mkdir -p $R
python print_versions.py   | tee $R/versions.txt
python train_baseline.py   | tee $R/baseline_log.txt        # task 1
python prune_experiments.py | tee $R/pruning_log.txt        # task 2
python distill.py          | tee $R/distillation_log.txt    # task 4 (students are needed by the latency script)
python latency_size.py     | tee $R/latency_size_log.txt    # task 3
python build_summary.py    | tee $R/summary_log.txt         # task 5
python summarize.py                                          # Markdown tables for report.md
