"""Lab 6, task 6: gradient accumulation. batch 64 x accumulation 4 should behave like batch 256.
1) exact check on one batch: accumulated gradient == large-batch gradient.
2) 5-epoch training comparison: [256 x 1], [64 x 4], and [64 x 1] as a reference."""
import torch
import torch.nn as nn

from pipeline import UmudConvClassifier, set_seed
from studies_common import RESULTS, plt, run_train, write_csv

# --- 1) gradient equivalence on a single batch of 256 samples
set_seed(42)
model, crit = UmudConvClassifier(), nn.CrossEntropyLoss()
x, y = torch.randn(256, 1, 28, 28), torch.randint(0, 10, (256,))
model.zero_grad(); crit(model(x), y).backward()
g_big = [p.grad.clone() for p in model.parameters()]
model.zero_grad()
for xb, yb in zip(x.chunk(4), y.chunk(4)):
    (crit(model(xb), yb) / 4).backward()      # scale by 1/accumulation, gradients add up
max_diff = max((a - p.grad).abs().max().item() for a, p in zip(g_big, model.parameters()))
print(f"max |grad(batch 256) - grad(4 x 64 accumulated)| = {max_diff:.2e}")
write_csv("accumulation_gradient_check.csv", [dict(max_abs_gradient_difference=f"{max_diff:.3e}")])

# --- 2) training behaviour
CASES = {"batch256_accum1": ["data.batch_size=256", "train.accumulation_steps=1"],
         "batch64_accum4": ["data.batch_size=64", "train.accumulation_steps=4"],
         "batch64_accum1": ["data.batch_size=64", "train.accumulation_steps=1"]}
rows, hist = [], {}
for name, o in CASES.items():
    r = run_train(f"accum_{name}", "grad_accumulation", [*o, "train.epochs=5", "scheduler.name=none"])
    hist[name] = r["history"]
    h = r["history"]
    rows.append(dict(setting=name, effective_batch=int(o[0].split("=")[1]) * int(o[1].split("=")[1]),
                     optimizer_steps_per_epoch=h[0]["samples"] // (int(o[0].split("=")[1]) * int(o[1].split("=")[1])),
                     final_train_loss=round(h[-1]["train_loss"], 4), final_val_acc=round(h[-1]["val_acc"], 4),
                     test_acc=round(r["test_acc"], 4), median_epoch_s=round(r["median_epoch_time_s"], 2)))
a, b = hist["batch256_accum1"], hist["batch64_accum4"]
rows.append(dict(setting="max |difference| 256x1 vs 64x4 over 5 epochs", effective_batch="",
                 optimizer_steps_per_epoch="", final_train_loss=round(max(abs(p["train_loss"] - q["train_loss"]) for p, q in zip(a, b)), 4),
                 final_val_acc=round(max(abs(p["val_acc"] - q["val_acc"]) for p, q in zip(a, b)), 4), test_acc="", median_epoch_s=""))
write_csv("accumulation_study.csv", rows)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in hist.items():
    ep = [e["epoch"] for e in h]
    ax[0].plot(ep, [e["train_loss"] for e in h], marker="o", label=name); ax[1].plot(ep, [e["val_acc"] for e in h], marker="o", label=name)
ax[0].set(title="Training loss", xlabel="epoch"); ax[1].set(title="Validation accuracy", xlabel="epoch"); ax[0].legend()
fig.tight_layout(); fig.savefig(RESULTS / "accumulation_study.png", dpi=130)
