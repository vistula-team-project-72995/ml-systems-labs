"""Lab 7, task 4: knowledge distillation. Teacher = oversized baseline (~986k parameters), student = ~98k parameters.
Loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(...), T = 4, alpha = 0.5.
Three student variants, each trained with 3 seeds (the differences are small, so one seed would not be convincing):
  plain       - no teacher, cross-entropy only
  kd          - distillation, standard direction KL(teacher || student)
  kd_reverse  - distillation, literal reading of the manual: KL(student || teacher)
All three use the same recipe: SGD lr 0.05 with a 200-step linear warm-up. Without warm-up the distilled students often
collapsed to chance accuracy (the teacher is very confident, so the first full-size steps are too violent); the plain
student survived, so the warm-up is applied to every variant to keep the comparison fair.
LAB7_SEEDS=42 (environment variable) restricts the run to one seed, e.g. for a quick check."""
import os
import csv
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EPOCHS, MIN_VALID_ACC, RESULTS, accuracy, load_fashion, load_model, logits_of, make_student, n_params, save_model,
                    set_seed, train)

SEEDS, T, ALPHA, WARMUP = [int(x) for x in os.environ.get("LAB7_SEEDS", "42,43,44").split(",")], 4.0, 0.5, 200

# self-check of the loss against the explicit formulas (both KL directions)
import torch, torch.nn.functional as F
from common import kd_loss
s_, t_, y_ = torch.randn(32, 10), torch.randn(32, 10), torch.randint(0, 10, (32,))
ps, pt = F.softmax(s_ / T, 1), F.softmax(t_ / T, 1)
ce_ = F.cross_entropy(s_, y_)
kl_t_s = (pt * (pt.log() - ps.log())).sum(1).mean()      # KL(teacher || student)
kl_s_t = (ps * (ps.log() - pt.log())).sum(1).mean()      # KL(student || teacher)
assert abs(kd_loss(s_, t_, y_, T, ALPHA).item() - (ALPHA * ce_ + (1 - ALPHA) * T * T * kl_t_s).item()) < 1e-5
assert abs(kd_loss(s_, t_, y_, T, ALPHA, reverse=True).item() - (ALPHA * ce_ + (1 - ALPHA) * T * T * kl_s_t).item()) < 1e-5
assert abs(kd_loss(t_, t_, y_, T, ALPHA).item() - ALPHA * F.cross_entropy(t_, y_).item()) < 1e-5   # identical logits -> KL = 0
print("distillation loss self-check passed")
data = load_fashion()
teacher = load_model("baseline")
t_logits = logits_of(teacher, data["Xtr"])            # teacher outputs for all 55k training images, computed once
t_test = accuracy(teacher, data["Xte"], data["yte"])
print(f"teacher test accuracy {t_test:.4f}")

VARIANTS = {"plain": dict(), "kd": dict(teacher_logits=t_logits), "kd_reverse": dict(teacher_logits=t_logits, kd_reverse=True)}
runs, curves = [], {}
for seed in SEEDS:
    for name, kw in VARIANTS.items():
        set_seed(seed)
        student = make_student()
        hist, secs = train(student, data, EPOCHS["student"], lr=0.05, wd=5e-4, seed=seed, T=T, alpha=ALPHA, warmup=WARMUP, tag=f"student {name} seed {seed}", **kw)
        runs.append(dict(variant=name, seed=seed, parameters=n_params(student), val_acc=round(hist[-1]["val_acc"], 4),
                         test_acc=round(accuracy(student, data["Xte"], data["yte"]), 4), train_time_s=round(secs, 1)))
        curves[(name, seed)] = [h["val_acc"] for h in hist]
        if runs[-1]["test_acc"] < MIN_VALID_ACC:
            print(f"WARNING: {name} seed {seed} collapsed to {runs[-1]['test_acc']:.3f} accuracy - this run is invalid", flush=True)
        if seed == SEEDS[0]:
            save_model(student, f"student_{name}_s{seed}")
        print(runs[-1], flush=True)
with open(RESULTS / "distillation_runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(runs[0].keys())); w.writeheader(); w.writerows(runs)

summary = []
for name in VARIANTS:
    r = [x for x in runs if x["variant"] == name]
    accs = [x["test_acc"] for x in r]
    summary.append(dict(variant=name, parameters=r[0]["parameters"], test_acc_mean=round(statistics.mean(accs), 4),
                        test_acc_std=round(statistics.stdev(accs), 4) if len(accs) > 1 else 0.0, test_acc_min=min(accs), test_acc_max=max(accs),
                        val_acc_mean=round(statistics.mean(x["val_acc"] for x in r), 4), train_time_s_mean=round(statistics.mean(x["train_time_s"] for x in r), 1)))
summary.append(dict(variant="teacher (baseline)", parameters=n_params(teacher), test_acc_mean=round(t_test, 4), test_acc_std=0.0,
                    test_acc_min=round(t_test, 4), test_acc_max=round(t_test, 4), val_acc_mean="", train_time_s_mean=""))
with open(RESULTS / "distillation_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colors = {"plain": "tab:gray", "kd": "tab:blue", "kd_reverse": "tab:orange"}
for s in summary[:3]:
    ax[0].bar(s["variant"], s["test_acc_mean"], yerr=s["test_acc_std"], color=colors[s["variant"]], capsize=4)
    for x in [r for r in runs if r["variant"] == s["variant"]]:
        ax[0].scatter(s["variant"], x["test_acc"], color="k", s=14, zorder=3)
ax[0].axhline(t_test, color="red", ls=":", label=f"teacher {t_test:.4f}")
lo = min(r["test_acc"] for r in runs) - 0.01
ax[0].set_ylim(lo, t_test + 0.01); ax[0].set(ylabel="test accuracy", title="Student (98k params): mean, std and each seed"); ax[0].legend()
for name in VARIANTS:
    ax[1].plot(range(1, EPOCHS["student"] + 1), curves[(name, SEEDS[0])], marker="o", color=colors[name], label=name)
ax[1].set(xlabel="epoch", ylabel="validation accuracy", title=f"Validation accuracy, seed {SEEDS[0]}"); ax[1].legend()
fig.tight_layout(); fig.savefig(RESULTS / "distillation.png", dpi=130)
