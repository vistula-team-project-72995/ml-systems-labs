"""Lab 6, task 2: profile ONE epoch with torch.profiler and report the share of time spent on
data loading, forward pass, backward pass and optimiser step.
Two views: torch.profiler (record_function labels) and plain wall-clock timers of an un-profiled epoch."""
import argparse
import csv

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from pipeline import (build_datasets, build_loaders, build_model, build_optimizer, load_config, mlflow_experiment,
                      set_seed, train_one_epoch)
from studies_common import CONFIG, RESULTS, plt

cfg = load_config(CONFIG, ["data.num_workers=0"])  # 0 workers: loading happens in the main process and can be timed
set_seed(cfg["seed"])
train_ds, val_ds, test_ds = build_datasets(cfg)
loader, _, _, _ = build_loaders(cfg, train_ds, val_ds, test_ds)
model, crit = build_model(cfg), nn.CrossEntropyLoss()
opt = build_optimizer(cfg, model.parameters())
device = torch.device("cpu")

warm = train_one_epoch(model, loader, opt, crit, device)             # warm-up epoch, also gives un-profiled timers
manual = {"data_loading": warm["data_wait_s"], "forward": warm["forward_s"], "backward": warm["backward_s"], "optimizer_step": warm["step_s"]}

with profile(activities=[ProfilerActivity.CPU]) as prof:
    train_one_epoch(model, loader, opt, crit, device, labels=True)   # the profiled epoch
events = {e.key: e for e in prof.key_averages()}
prof_us = {k: events[k].cpu_time_total for k in manual}              # microseconds

rows = []
for k in manual:
    rows.append(dict(phase=k, profiler_ms=round(prof_us[k] / 1e3, 1), profiler_share_pct=round(100 * prof_us[k] / sum(prof_us.values()), 1),
                     wallclock_ms=round(manual[k] * 1e3, 1), wallclock_share_pct=round(100 * manual[k] / sum(manual.values()), 1)))
with open(RESULTS / "profile_breakdown.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
(RESULTS / "profile_top_ops.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
for r in rows:
    print(r)

fig, ax = plt.subplots(figsize=(8, 3.6))
names = [r["phase"] for r in rows]
ax.barh([n + " (profiler)" for n in names], [r["profiler_share_pct"] for r in rows], label="torch.profiler")
ax.barh([n + " (wall clock)" for n in names], [r["wallclock_share_pct"] for r in rows], label="wall-clock timers")
ax.set(xlabel="share of epoch time (%)", title="Where one training epoch spends its time (batch 128, 0 workers)"); ax.legend()
fig.tight_layout(); fig.savefig(RESULTS / "profile_breakdown.png", dpi=130)

mlflow, exp_id = mlflow_experiment(cfg)
with mlflow.start_run(experiment_id=exp_id, run_name="profile_one_epoch", tags={"study": "profiling"}):
    mlflow.log_metrics({f"share_{r['phase']}_pct": r["profiler_share_pct"] for r in rows})
    for f in ("profile_breakdown.csv", "profile_top_ops.txt", "profile_breakdown.png"):
        mlflow.log_artifact(str(RESULTS / f), artifact_path="profile")
