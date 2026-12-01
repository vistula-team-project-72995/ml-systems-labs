"""Helpers for the study scripts: every configuration is run as a separate `train.py` process, so that peak
memory is measured per run and runs cannot influence each other. `--smoke` uses a tiny synthetic config."""
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB_DIR = Path(__file__).resolve().parent.parent
SMOKE = "--smoke" in sys.argv
CONFIG = LAB_DIR / "configs" / ("smoke.yaml" if SMOKE else "base.yaml")
REL_RESULTS = "results/_smoke" if SMOKE else "results"
RESULTS = LAB_DIR / REL_RESULTS
RESULTS.mkdir(parents=True, exist_ok=True)


def run_train(name, study, overrides):
    """Run one training configuration in a fresh process; returns its JSON summary."""
    out = RESULTS / "runs" / f"{name}.json"
    cmd = [sys.executable, str(LAB_DIR / "src" / "train.py"), "--config", str(CONFIG), "--out", str(out), "--set",
           f"mlflow.run_name={name}", f"mlflow.study={study}", "mlflow.log_checkpoint=false",
           f"checkpoint.dir={REL_RESULTS}/checkpoints/{name}", *overrides]
    print(f"\n=== {name}: {' '.join(overrides)}", flush=True)
    subprocess.run(cmd, check=True)
    return json.loads(out.read_text())


def med(values):
    return statistics.median(list(values))


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {RESULTS / name}")
