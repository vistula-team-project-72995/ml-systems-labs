"""Lab 7, task 3: latency and on-disk size, dense vs sparse.
Single-sample latency: 1 CPU thread, 20 warm-up calls, then 100 timed calls, MEDIAN reported (p95 also shown).
The baseline is measured again at the very end as a control for measurement drift."""
import copy
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common import (ASSUMED_POWER_W, MIN_VALID_ACC, RESULTS, CSRLinear, accuracy, latency_ms, load_fashion, load_model, macs, make_masks,
                    n_nonzero, n_params, prunable_zero_fraction, size_report, to_csr_fc, set_seed)

set_seed(42)
data = load_fashion()
MODELS = [("baseline (dense)", "baseline"), ("global 90%, dense kernels", "global_90"), ("global 95%, dense kernels", "global_95"),
          ("layer-wise 90%, dense kernels", "layerwise_90"), ("layer-wise 95%, dense kernels", "layerwise_95"),
          ("structured 10% filters", "structured_10"), ("structured 25% filters", "structured_25"), ("structured 50% filters", "structured_50"),
          ("student, plain", "student_plain_s42"), ("student, distilled", "student_kd_s42")]
CSR_VARIANTS = [("global 90% + CSR sparse FC layers", "global_90"), ("global 95% + CSR sparse FC layers", "global_95"), ("layer-wise 95% + CSR sparse FC layers", "layerwise_95")]

rows = []
def add(label, model, size_model=None, note="", base_ms=None):
    lat1, p95 = latency_ms(model, 1, repeats=300)   # 300 timed calls (the manual asks for at least 100)
    lat128, _ = latency_ms(model, 128, repeats=30)
    ref = size_model or model
    base_ms = base_ms or (rows[0]["latency_b1_ms"] if rows else lat1)
    row = dict(model=label, parameters=n_params(ref), nonzero_params=n_nonzero(ref), sparsity=round(prunable_zero_fraction(ref), 4),
               macs_dense=macs(ref), macs_nonzero=macs(ref, effective=True), latency_b1_ms=round(lat1, 4), latency_b1_p95_ms=round(p95, 4),
               latency_b128_ms=round(lat128, 3), speedup_b1=round(base_ms / lat1, 2), energy_est_uJ=round(lat1 * ASSUMED_POWER_W * 1000, 1),
               test_acc=round(accuracy(ref, data["Xte"], data["yte"]), 4), note=note, **size_report(ref))
    assert row["test_acc"] >= MIN_VALID_ACC, f"{label}: accuracy {row['test_acc']} - the model is broken, its latency would be meaningless"
    rows.append(row); print({k: row[k] for k in ("model", "latency_b1_ms", "latency_b128_ms", "speedup_b1", "dense_bytes", "csr_bytes")}, flush=True)

for label, name in MODELS:
    add(label, load_model(name))
for label, name in CSR_VARIANTS:
    dense = load_model(name)
    sp = to_csr_fc(dense)
    diff = (sp(data["Xte"][:64]) - dense(data["Xte"][:64])).abs().max().item()
    assert diff < 1e-3, f"CSR model output differs by {diff}"
    add(label, sp, size_model=dense, note=f"max output diff vs dense {diff:.1e}")
add("baseline (dense), re-measured at the end", load_model("baseline"), base_ms=rows[0]["latency_b1_ms"], note="control for measurement drift")
with open(RESULTS / "latency_size.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---- micro-benchmark of ONE layer (fc1, 1152 -> 768): dense matmul vs CSR sparse matmul at controlled sparsity
base = load_model("baseline")
W, b = base.fc1.weight.detach(), base.fc1.bias.detach()
micro = []
for s in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
    Wm = W * make_masks(base, "layerwise", s)["fc1.weight"]
    lin = torch.nn.Linear(W.shape[1], W.shape[0]); lin.weight.data, lin.bias.data = Wm.clone(), b.clone()
    csr = CSRLinear(lin)
    for batch in (1, 128):
        x = torch.randn(batch, W.shape[1])
        assert (csr(x) - lin(x)).abs().max().item() < 1e-3
        def t(fn):
            import time, statistics
            torch.set_num_threads(1)
            with torch.inference_mode():
                for _ in range(20): fn(x)
                ts = []
                for _ in range(200 if batch == 1 else 50):
                    t0 = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t0) * 1e6)
            return statistics.median(ts)
        d, c = t(lin), t(csr)
        micro.append(dict(sparsity=s, batch=batch, dense_us=round(d, 1), csr_us=round(c, 1), csr_speedup=round(d / c, 2)))
with open(RESULTS / "fc1_microbenchmark.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(micro[0].keys())); w.writeheader(); w.writerows(micro)
for m in micro: print(m)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for batch, style in [(1, "-o"), (128, "--s")]:
    r = [m for m in micro if m["batch"] == batch]
    ax[0].plot([m["sparsity"] for m in r], [m["csr_speedup"] for m in r], style, label=f"batch {batch}")
ax[0].axhline(1.0, color="grey", ls=":"); ax[0].set(xlabel="sparsity of fc1", ylabel="CSR speed-up over dense (x)", title="One layer: sparse CSR vs dense matmul"); ax[0].legend()
labels = [r["model"].replace(", dense kernels", "").replace(" + CSR sparse FC layers", " +CSR FC") for r in rows[:-1]]
ax[1].barh(labels[::-1], [r["latency_b1_ms"] for r in rows[:-1]][::-1])
ax[1].set(xlabel="median single-sample latency (ms, 1 thread)", title="End-to-end latency"); ax[1].tick_params(axis="y", labelsize=7)
fig.tight_layout(); fig.savefig(RESULTS / "latency_size.png", dpi=130)
