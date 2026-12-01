#!/usr/bin/env bash
# Reproduce every result of Lab 6. Run from the repo root with the project environment active:
#   conda activate mlsys && bash lab06/run_all.sh
# The first run downloads Fashion-MNIST into <repo>/data (git-ignored). Expect roughly 15-40 minutes in total.
set -euo pipefail
cd "$(dirname "$0")/src"
R=../results
rm -rf $R/mlflow.db $R/mlartifacts $R/runs $R/checkpoints      # start from a clean MLflow store
mkdir -p $R
python print_versions.py                                      | tee $R/versions.txt
python train.py --config ../configs/base.yaml --out $R/main_run.json | tee $R/main_run_log.txt   # task 1
python profile_epoch.py                                       | tee $R/profile_log.txt          # task 2
python study_workers.py                                       | tee $R/workers_log.txt          # task 3
python study_batch_size.py                                    | tee $R/batch_size_log.txt       # task 4
python study_schedulers.py                                    | tee $R/schedulers_log.txt       # task 5
python study_accumulation.py                                  | tee $R/accumulation_log.txt     # task 6
python study_resume.py                                        | tee $R/resume_log.txt           # task 7
python export_mlflow_runs.py
python summarize.py                                           # Markdown tables for report.md
