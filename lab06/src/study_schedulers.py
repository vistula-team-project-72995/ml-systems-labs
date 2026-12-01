"""Lab 6, task 5: StepLR vs CosineAnnealingLR vs ReduceLROnPlateau, for SGD+momentum and for Adam.
Every run has the same 10-epoch budget, batch size and seed."""
from studies_common import RESULTS, plt, run_train, write_csv

OPTS = {"sgd": ["optimizer.name=sgd", "optimizer.lr=0.05", "optimizer.momentum=0.9"],
        "adam": ["optimizer.name=adam", "optimizer.lr=0.001"]}
rows, histories = [], {}
for opt, o_args in OPTS.items():
    for sched in ["step", "cosine", "plateau"]:
        r = run_train(f"sched_{opt}_{sched}", "scheduler", [*o_args, f"scheduler.name={sched}", "train.epochs=10"])
        h = r["history"]
        histories[(opt, sched)] = h
        rows.append(dict(optimizer=opt, scheduler=sched, best_val_acc=round(max(e["val_acc"] for e in h), 4),
                         final_val_acc=round(h[-1]["val_acc"], 4), final_train_loss=round(h[-1]["train_loss"], 4),
                         final_lr=f"{h[-1]['lr']:.2e}", test_acc=round(r["test_acc"], 4)))
write_csv("scheduler_study.csv", rows)

fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for col, opt in enumerate(OPTS):
    for sched in ["step", "cosine", "plateau"]:
        h = histories[(opt, sched)]
        ep = [e["epoch"] for e in h]
        ax[0][col].plot(ep, [e["val_acc"] for e in h], marker="o", label=sched)
        ax[1][col].plot(ep, [e["lr"] for e in h], marker="o", label=sched)
    ax[0][col].set(title=f"{opt}: validation accuracy", xlabel="epoch"); ax[0][col].legend()
    ax[1][col].set(title=f"{opt}: learning rate used in each epoch", xlabel="epoch", yscale="log")
fig.tight_layout(); fig.savefig(RESULTS / "scheduler_study.png", dpi=130)
