#!/usr/bin/env bash
set -euo pipefail
BATT=$(pmset -g batt | head -n 1)
echo "Power check: $BATT"
if echo "$BATT" | grep -qi "Battery Power" && [ "${ALLOW_BATTERY:-0}" != "1" ]; then
  echo "STOP: Plug in your MacBook charger first (Lab 9 requires AC power), then run: bash ~/ml-systems-labs/lab09/run_all.sh"
  exit 1
fi
cd ~/ml-systems-labs/lab09/src
/opt/anaconda3/envs/mlsys/bin/python benchmark_lab9.py | tee ../results/run_log.txt
echo "Plots saved in ~/ml-systems-labs/lab09/results/"
ls -la ~/ml-systems-labs/lab09/results/*.png ~/ml-systems-labs/lab09/results/*.csv
