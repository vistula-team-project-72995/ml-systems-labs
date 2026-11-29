#!/usr/bin/env bash
# Reproduce every result of Lab 5.  Run from the repo root with the project venv active:
#   source .venv/bin/activate && bash lab05/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/src"
python print_versions.py        | tee ../results/versions.txt
python verify_gradients.py      | tee ../results/gradient_check_log.txt
python train_moons.py           | tee ../results/train_moons_log.txt
python framework_inspect.py graph tensors | tee ../results/inspect_graph_tensors_log.txt
python framework_inspect.py exec          | tee ../results/exec_modes_log.txt
python framework_inspect.py contiguity    | tee ../results/contiguity_log.txt
python summarize.py             # Markdown tables for report.md
