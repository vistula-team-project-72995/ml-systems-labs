"""Lab 8, task 5: one table of the variants (baseline, pruned, distilled, dynamic quant, static quant, pruned+quant,
distilled+quant), accuracy-vs-latency and accuracy-vs-size plots, and a check of every variant against the platform budgets
of Lab 1 (Cloud, Edge, Mobile, TinyML)."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_common import BUDGETS, MODELS, RESULTS, ideal_int8_bytes, load_model, peak_activation_bytes_int8


def read(name):
    with open(RESULTS / name) as fh:
        return list(csv.DictReader(fh))


full = {r["variant"]: r for r in read("variants_full.csv")}
onnx_rows = {r["model"]: r for r in read("onnx_validation.csv")}
specs = {label: load_model(name).spec for label, name in MODELS}

# ---- the seven variants required by the manual
SEVEN = [("baseline", "baseline, fp32"), ("pruned (structured 50%)", "pruned (structured 50%), fp32"), ("distilled student", "distilled student, fp32"),
         ("dynamic quantization (baseline)", "baseline, dynamic int8"), ("static quantization (baseline)", "baseline, static int8"),
         ("pruned + static quantization", "pruned (structured 50%), static int8"), ("distilled + static quantization", "distilled student, static int8")]
table = []
for name, key in SEVEN:
    r = full[key]
    ort = onnx_rows.get(r["base_model"]) if r["precision"] == "fp32" else None
    table.append({"variant": name, "precision": r["precision"], "backend": r["backend"], "parameters": f"{int(r['parameters']):,}", "size_MB": f"{int(r['size_bytes']) / 1e6:.3f}",
                  "test_accuracy": f"{float(r['test_acc']) * 100:.2f}%", "latency_b1_ms": r["latency_b1_ms"], "speedup_b1": f"{float(r['speedup_b1']):.2f}x",
                  "latency_b128_ms": r["latency_b128_ms"], "ONNX_Runtime_fp32_latency_b1_ms": ort["ort_latency_b1_ms"] if ort else "-"})
with open(RESULTS / "variant_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)

# ---- every variant (PyTorch + ONNX Runtime) against the Lab 1 budgets
variants = [dict(variant=r["variant"], base=r["base_model"], precision=r["precision"], size=int(r["size_bytes"]), acc=float(r["test_acc"]), lat=float(r["latency_b1_ms"]))
            for r in full.values() if "control" not in r["variant"]]
for label, _ in MODELS:
    o = onnx_rows[label]
    variants.append(dict(variant=f"{label}, ONNX Runtime fp32", base=label, precision="ONNX fp32", size=int(o["onnx_size_bytes"]), acc=float(o["ort_test_acc"]), lat=float(o["ort_latency_b1_ms"])))
fit = []
for v in variants:
    row = {"variant": v["variant"], "size_MB": f"{v['size'] / 1e6:.3f}", "latency_b1_ms": f"{v['lat']:.3f}", "test_accuracy": f"{v['acc'] * 100:.2f}%"}
    for plat, (max_ms, max_bytes) in BUDGETS.items():
        row[plat] = ("fits" if v["lat"] <= max_ms and v["size"] <= max_bytes else
                     "size too large" if v["size"] > max_bytes and v["lat"] <= max_ms else "latency too high" if v["lat"] > max_ms and v["size"] <= max_bytes else "both exceeded")
    int8 = v["precision"] == "static int8"          # only a fully int8 model has an all-int8 payload (dynamic keeps conv layers in float32)
    row["ideal_int8_payload_KB"] = f"{ideal_int8_bytes(specs[v['base']]) / 1e3:.1f}" if int8 else "-"
    row["peak_activation_KB_int8"] = f"{peak_activation_bytes_int8(specs[v['base']]) / 1e3:.1f}" if int8 else "-"
    fit.append(row)
with open(RESULTS / "deployment_fit.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fit[0].keys())); w.writeheader(); w.writerows(fit)

# ---- plots
colors = {"baseline": "tab:blue", "pruned (structured 50%)": "tab:green", "distilled student": "tab:red"}
marks = {"fp32": "o", "dynamic int8": "s", "static int8": "^", "ONNX fp32": "D"}
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for v in variants:
    for a, x in zip(ax, ("lat", "size")):
        a.scatter(v[x] / (1e6 if x == "size" else 1), v["acc"] * 100, c=colors[v["base"]], marker=marks[v["precision"]], s=70, edgecolor="k", zorder=3)
ax[0].set(xlabel="single-image latency (ms, 1 thread, lower is better)", ylabel="test accuracy (%)", title="Accuracy vs latency")
ax[1].set(xlabel="model size (MB, log scale, lower is better)", ylabel="test accuracy (%)", title="Accuracy vs size", xscale="log")
for a in ax:
    a.grid(alpha=0.3)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in colors.items()] + [plt.Line2D([], [], marker=m, ls="", color="grey", markeredgecolor="k", label=k) for k, m in marks.items()]
ax[1].legend(handles=handles, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(RESULTS / "variants.png", dpi=130)
print("saved variant_table.csv, deployment_fit.csv, variants.png")
