"""Lab 7, task 5: one table organised by the Chapter 9 efficiency pillars (data, model, compute, energy)."""
import csv
import json

from common import ASSUMED_POWER_W, EPOCHS, RESULTS


def read(name):
    with open(RESULTS / name) as fh:
        return list(csv.DictReader(fh))


base = json.loads((RESULTS / "baseline_metrics.json").read_text())
lat = {r["model"]: r for r in read("latency_size.csv")}
unstr = {(r["mode"], float(r["target_sparsity"])): r for r in read("pruning_unstructured.csv")}
struct = {r["filters_removed"]: r for r in read("pruning_structured.csv")}
dist = {r["variant"]: r for r in read("distillation_summary.csv")}
mb = lambda b: f"{int(b) / 1e6:.2f}"
N = 55000


def row(name, l, acc, train_epochs, supervision, train_s):
    return {
        "model": name,
        "DATA: passes over 55k training images": train_epochs,
        "DATA: supervision": supervision,
        "MODEL: parameters (non-zero)": f"{int(float(l['parameters'])):,} ({int(float(l['nonzero_params'])):,})",
        "MODEL: test accuracy": f"{float(acc) * 100:.2f}%",
        "MODEL: size dense / CSR (MB)": f"{mb(l['dense_bytes'])} / {mb(l['csr_bytes'])}",
        "COMPUTE: MACs per image dense / non-zero (M)": f"{int(float(l['macs_dense'])) / 1e6:.2f} / {int(float(l['macs_nonzero'])) / 1e6:.2f}",
        "COMPUTE: latency batch 1 (ms, speed-up)": f"{float(l['latency_b1_ms']):.3f} ({float(l['speedup_b1']):.2f}x)",
        f"ENERGY: est. per inference (uJ, {ASSUMED_POWER_W:g} W assumed)": f"{float(l['energy_est_uJ']):.0f}",
        "ENERGY: training time (s)": f"{float(train_s):.0f}",
    }


# the two students share one architecture; their single-sample latency is taken from the repeated control experiment
chk = RESULTS / "student_latency_check.csv"
if chk.exists():
    import statistics
    rows_c = list(csv.DictReader(open(chk)))
    b_ms = statistics.median(float(r["latency_b1_ms"]) for r in rows_c if r["model"] == "baseline")
    s_ms = statistics.median(float(r["latency_b1_ms"]) for r in rows_c if r["model"].startswith("student"))
    for key in ("student, plain", "student, distilled"):
        lat[key] = dict(lat[key], latency_b1_ms=s_ms, speedup_b1=b_ms / s_ms, energy_est_uJ=s_ms * ASSUMED_POWER_W * 1000)
    print(f"student latency taken from {chk.name}: {s_ms:.4f} ms (baseline in the same session {b_ms:.4f} ms)")

ft = EPOCHS["baseline"] + EPOCHS["finetune"]
g90, s50 = unstr[("global", 0.9)], struct["50%"]
out = [
    row("Baseline CNN (teacher)", lat["baseline (dense)"], base["test_acc"], EPOCHS["baseline"], "hard labels", base["train_time_s"]),
    row("Global pruning 90%, dense kernels", lat["global 90%, dense kernels"], g90["test_acc_finetuned"], ft, "hard labels", base["train_time_s"] + float(g90["finetune_time_s"])),
    row("Global pruning 90% + CSR sparse FC", lat["global 90% + CSR sparse FC layers"], g90["test_acc_finetuned"], ft, "hard labels", base["train_time_s"] + float(g90["finetune_time_s"])),
    row("Structured pruning 50% of filters", lat["structured 50% filters"], s50["test_acc_finetuned"], ft, "hard labels", base["train_time_s"] + float(s50["finetune_time_s"])),
    row("Student, plain (98k)", lat["student, plain"], dist["plain"]["test_acc_mean"], EPOCHS["student"], "hard labels", dist["plain"]["train_time_s_mean"]),
    row("Student, distilled (98k)", lat["student, distilled"], dist["kd"]["test_acc_mean"], EPOCHS["student"], "hard labels + teacher soft labels (needs the trained teacher)", dist["kd"]["train_time_s_mean"]),
]
with open(RESULTS / "efficiency_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved", RESULTS / "efficiency_summary.csv")
