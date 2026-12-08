"""Lab 8, tasks 2, 3 and 5 (measurements): dynamic and static post-training quantization of the three Lab 7 models
(baseline, structured-pruned 50%, distilled student), plus the calibration experiment.
Latency protocol as in Lab 7: PyTorch eager mode, 1 CPU thread, single image = median of 300 calls after 20 warm-up calls,
batch 128 = median of 30 calls."""
import csv

from q_common import (MODELS, RESULTS, accuracy, c7, dynamic_quantize, latency_ms, load_fashion, load_model, set_engine,
                      set_seed, state_bytes, static_quantize, torch, check_inputs)

check_inputs()
set_seed(42)
engine = set_engine()
data = load_fashion()
Xte, yte = data["Xte"], data["yte"]
print(f"quantization backend: {engine} (supported: {torch.backends.quantized.supported_engines})")

# 500 random training images for calibration (fixed seed, drawn from the training split only)
calib_idx = torch.randperm(len(data["Xtr"]), generator=torch.Generator().manual_seed(42))[:500]
calib_x = data["Xtr"][calib_idx]

rows = []
base_ms = None


def measure(label, base, precision, model, n_params):
    global base_ms
    lat1, p95 = latency_ms(model, 1, repeats=300)
    lat128, _ = latency_ms(model, 128, repeats=30)
    base_ms = base_ms or lat1
    rows.append(dict(variant=label, base_model=base, precision=precision, backend=engine if "int8" in precision else "-", parameters=n_params,
                     size_bytes=state_bytes(model), test_acc=round(accuracy(model, Xte, yte), 4), latency_b1_ms=round(lat1, 4), latency_b1_p95_ms=round(p95, 4),
                     latency_b128_ms=round(lat128, 3), speedup_b1=round(base_ms / lat1, 2)))
    print({k: rows[-1][k] for k in ("variant", "test_acc", "size_bytes", "latency_b1_ms", "latency_b128_ms", "speedup_b1")}, flush=True)


for label, name in MODELS:
    fp = load_model(name)
    n = c7.n_params(fp)
    measure(f"{label}, fp32", label, "fp32", fp, n)
    measure(f"{label}, dynamic int8", label, "dynamic int8", dynamic_quantize(fp), n)
    measure(f"{label}, static int8", label, "static int8", static_quantize(fp, calib_x), n)
measure("baseline, fp32 (re-measured at the end, control)", "baseline", "fp32", load_model("baseline"), c7.n_params(load_model("baseline")))
with open(RESULTS / "variants_full.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---- calibration experiment (baseline, static int8): does the calibration subset matter?
base = load_model("baseline")
ytr = data["ytr"]
one_class = data["Xtr"][(ytr == 9).nonzero().flatten()[:500]]                       # only ankle boots
sets = {"500 random training images (used above)": calib_x,
        "500 images of ONE class (ankle boot)": one_class,
        "5 random training images": calib_x[:5],
        "500 images of Gaussian noise": torch.randn(500, 1, 28, 28)}
cal_rows = []
for desc, cx in sets.items():
    q = static_quantize(base, cx)
    cal_rows.append(dict(calibration_set=desc, images=len(cx), input_scale=f"{q.quant.scale.item():.5f}", input_zero_point=int(q.quant.zero_point.item()),
                         conv1_out_scale=f"{q.conv1.scale:.5f}", conv3_out_scale=f"{q.conv3.scale:.5f}", fc1_out_scale=f"{q.fc1.scale:.5f}",
                         test_acc=round(accuracy(q, Xte, yte), 4)))
    print(cal_rows[-1], flush=True)
with open(RESULTS / "calibration_experiment.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(cal_rows[0].keys())); w.writeheader(); w.writerows(cal_rows)
