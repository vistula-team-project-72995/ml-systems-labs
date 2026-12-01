"""Lab 6, task 4: batch-size study [32, 64, 128, 256, 512]: throughput, peak memory, accuracy after 5 epochs.
Learning rate is kept fixed (0.05) so that only the batch size changes."""
from studies_common import RESULTS, med, plt, run_train, write_csv

rows = []
for bs in [32, 64, 128, 256, 512]:
    r = run_train(f"batch_{bs}", "batch_size", [f"data.batch_size={bs}", "train.epochs=5", "scheduler.name=none"])
    h = r["history"]
    rows.append(dict(batch_size=bs, steps_per_epoch=h[0]["samples"] // bs, throughput_samples_s=round(med(e["throughput"] for e in h)),
                     peak_rss_mb=round(r["peak_rss_mb"], 1), final_train_loss=round(h[-1]["train_loss"], 4),
                     final_val_acc=round(h[-1]["val_acc"], 4), test_acc=round(r["test_acc"], 4)))
write_csv("batch_size_study.csv", rows)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
x = [str(r["batch_size"]) for r in rows]
for a, key, title in zip(ax, ["throughput_samples_s", "peak_rss_mb", "test_acc"], ["Throughput (samples/s)", "Peak RSS (MB)", "Test accuracy after 5 epochs"]):
    a.plot(x, [r[key] for r in rows], marker="o"); a.set(xlabel="batch size", title=title)
fig.tight_layout(); fig.savefig(RESULTS / "batch_size_study.png", dpi=130)
