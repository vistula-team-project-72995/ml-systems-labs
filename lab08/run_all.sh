#!/usr/bin/env bash
# Reproduce every result of Lab 8. Run from the repo root with the project environment active (needs: pip install onnx onnxruntime):
#   conda activate mlsys && bash lab08/run_all.sh
# Requires the Lab 7 checkpoints (lab07/results/checkpoints). Expect about 5-10 minutes.
set -euo pipefail
cd "$(dirname "$0")/src"
R=../results
mkdir -p $R
python print_versions.py | tee $R/versions.txt
python manual_quant.py   | tee $R/manual_quant_log.txt     # task 1
python quantize_models.py | tee $R/quantize_log.txt        # tasks 2, 3
python onnx_export.py    | tee $R/onnx_log.txt            # task 4
python build_table.py    | tee $R/table_log.txt           # task 5
python summarize.py                                        # Markdown tables for report.md
