"""Lab 6, task 3: vary DataLoader num_workers in [0, 1, 2, 4, 8] and find the bottleneck.
Protocol: 1 warm-up epoch + 5 timed epochs per setting, median reported."""
from studies_common import RESULTS, med, plt, run_train, write_csv

rows = []
for nw in [0, 1, 2, 4, 8]:
    r = run_train(f"workers_{nw}", "num_workers", [f"data.num_workers={nw}", "train.epochs=6", "scheduler.name=none"])
    timed = r["history"][1:]  # epoch 1 = warm-up (worker start-up, caches)
    epoch_s = med(h["epoch_time_s"] for h in timed)
    wait_s = med(h["data_wait_s"] for h in timed)
    rows.append(dict(num_workers=nw, median_epoch_s=round(epoch_s, 3), throughput_samples_s=round(med(h["throughput"] for h in timed)),
                     data_wait_s=round(wait_s, 3), compute_s=round(epoch_s - wait_s, 3),
                     data_wait_share_pct=round(100 * wait_s / epoch_s, 1)))
write_csv("workers_study.csv", rows)
best = min(rows, key=lambda r: r["median_epoch_s"])
print(f"fastest setting: num_workers={best['num_workers']} ({best['median_epoch_s']} s/epoch)")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = [str(r["num_workers"]) for r in rows]
ax[0].plot(x, [r["median_epoch_s"] for r in rows], marker="o"); ax[0].set(xlabel="num_workers", ylabel="median epoch time (s)", title="Epoch time vs workers")
ax[1].bar(x, [r["compute_s"] for r in rows], label="compute (fwd+bwd+step)")
ax[1].bar(x, [r["data_wait_s"] for r in rows], bottom=[r["compute_s"] for r in rows], label="waiting for data")
ax[1].set(xlabel="num_workers", ylabel="seconds per epoch", title="Where the epoch time goes"); ax[1].legend()
fig.tight_layout(); fig.savefig(RESULTS / "workers_study.png", dpi=130)
