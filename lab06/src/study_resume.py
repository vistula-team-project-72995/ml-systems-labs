"""Lab 6, task 7: interrupt training after epoch 3, resume from the checkpoint, and compare with an
uninterrupted run of the same configuration (6 epochs)."""
from studies_common import REL_RESULTS, RESULTS, plt, run_train, write_csv

COMMON = ["train.epochs=6", "optimizer.name=sgd", "optimizer.lr=0.05", "scheduler.name=cosine"]
ref = run_train("resume_reference_uninterrupted", "resume", COMMON)
part = run_train("resume_interrupted_and_resumed", "resume", [*COMMON, "train.stop_after_epoch=3"])
assert part["interrupted"], "the first run should have been interrupted after epoch 3"
res = run_train("resume_interrupted_and_resumed", "resume",
                [*COMMON, f"checkpoint.resume_from={part['checkpoint']}", "train.stop_after_epoch=null"])

rows = []
for a, b in zip(ref["history"], res["history"]):
    rows.append(dict(epoch=a["epoch"], phase="before interruption" if a["epoch"] <= 3 else "after resume",
                     ref_train_loss=round(a["train_loss"], 6), resumed_train_loss=round(b["train_loss"], 6),
                     ref_val_acc=round(a["val_acc"], 4), resumed_val_acc=round(b["val_acc"], 4),
                     abs_loss_diff=f"{abs(a['train_loss'] - b['train_loss']):.2e}"))
write_csv("resume_study.csv", rows)
print(f"max |train-loss difference| resumed vs uninterrupted: {max(float(r['abs_loss_diff']) for r in rows):.2e}")
print(f"test accuracy: uninterrupted {ref['test_acc']:.4f} | resumed {res['test_acc']:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for h, label, style in [(ref["history"], "uninterrupted", "-"), (res["history"], "interrupted at 3 + resumed", "--")]:
    ep = [e["epoch"] for e in h]
    ax[0].plot(ep, [e["train_loss"] for e in h], style, marker="o", label=label)
    ax[1].plot(ep, [e["val_acc"] for e in h], style, marker="o", label=label)
for a in ax:
    a.axvline(3, color="grey", ls=":"); a.set_xlabel("epoch")
ax[0].set(title="Training loss (dotted line = interruption)"); ax[1].set(title="Validation accuracy"); ax[0].legend()
fig.tight_layout(); fig.savefig(RESULTS / "resume_study.png", dpi=130)
