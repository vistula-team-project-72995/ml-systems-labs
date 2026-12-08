"""Lab 8, task 1: symmetric quantization by hand.
scale = max(|W|) / (2^(bits-1) - 1)   (127 for int8, 7 for 4-bit, 1 for 2-bit), zero-point 0,
q = clamp(round(W / scale), -qmax, qmax) stored as integers, reconstruction = q * scale.
Per-tensor: one scale for the whole tensor. Per-channel: one scale per output channel (filter / row)."""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_common import RESULTS, accuracy, load_fashion, load_model, set_seed, torch

PRIMARY = "conv3.weight"          # 128 x 64 x 3 x 3 = 73,728 weights
LAYERS = ["conv1.weight", "conv2.weight", "conv3.weight", "fc1.weight", "fc2.weight"]
BITS = [8, 4, 2]


def quantize(W, bits, per_channel):
    """Returns (integer tensor, scale tensor). Zero-point is 0 (symmetric)."""
    qmax = 2 ** (bits - 1) - 1
    amax = W.abs().flatten(1).max(1).values.view(-1, *[1] * (W.dim() - 1)) if per_channel else W.abs().max()
    scale = amax.clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(W / scale), -qmax, qmax)
    return q.to(torch.int8), scale


def dequantize(q, scale):
    return q.float() * scale


def stats(W, bits, per_channel):
    q, scale = quantize(W, bits, per_channel)
    Wq = dequantize(q, scale)
    err = W - Wq
    mse = err.pow(2).mean().item()
    qmax = 2 ** (bits - 1) - 1
    assert q.abs().max().item() <= qmax, "integer outside the representable range"
    assert (err.abs() <= scale / 2 + 1e-6).all(), "rounding error larger than half a step"          # sanity of the maths
    return dict(mse=mse, relative_mse=mse / W.pow(2).mean().item(), sqnr_db=10 * math.log10(W.pow(2).mean().item() / mse) if mse > 0 else float("inf"),
                max_abs_error=err.abs().max().item(), step_squared_over_12=(scale.pow(2).mean().item() / 12), zero_fraction=(q == 0).float().mean().item(),
                scale_min=scale.min().item(), scale_max=scale.max().item()), Wq


set_seed(42)
model = load_model("baseline")
sd = {k: v.detach() for k, v in model.state_dict().items()}

# --- (a) the chosen tensor, 3 bit widths x 2 granularities
rows = []
for bits in BITS:
    for pc in (False, True):
        s, _ = stats(sd[PRIMARY], bits, pc)
        rows.append(dict(tensor=PRIMARY, bits=bits, scaling="per-channel" if pc else "per-tensor", **{k: f"{v:.4e}" if isinstance(v, float) else v for k, v in s.items()}))
with open(RESULTS / "manual_quant_tensor.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"tensor {PRIMARY} shape {tuple(sd[PRIMARY].shape)}, max|W| = {sd[PRIMARY].abs().max().item():.4f}")
for r in rows:
    print(r["bits"], r["scaling"], "MSE", r["mse"], "SQNR dB", r["sqnr_db"])

# --- (b) the same for every weight tensor (MSE only)
rows_l = []
for name in LAYERS:
    for bits in BITS:
        for pc in (False, True):
            s, _ = stats(sd[name], bits, pc)
            rows_l.append(dict(tensor=name, shape="x".join(map(str, sd[name].shape)), bits=bits, scaling="per-channel" if pc else "per-tensor", mse=f"{s['mse']:.4e}", relative_mse=f"{s['relative_mse']:.4e}"))
with open(RESULTS / "manual_quant_layers.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_l[0].keys())); w.writeheader(); w.writerows(rows_l)

# --- (c) what the error does to accuracy: replace ALL weights by their quantized reconstruction (weights only, activations stay float)
data = load_fashion()
acc_rows = [dict(bits=32, scaling="float32 (reference)", test_acc=round(accuracy(model, data["Xte"], data["yte"]), 4))]
for bits in BITS:
    for pc in (False, True):
        m = load_model("baseline")
        with torch.no_grad():
            for name in LAYERS:
                p = dict(m.named_parameters())[name]
                p.copy_(stats(sd[name], bits, pc)[1])
        acc_rows.append(dict(bits=bits, scaling="per-channel" if pc else "per-tensor", test_acc=round(accuracy(m, data["Xte"], data["yte"]), 4)))
with open(RESULTS / "manual_quant_accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(acc_rows[0].keys())); w.writeheader(); w.writerows(acc_rows)
for r in acc_rows:
    print(r)

# --- plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
W = sd[PRIMARY]
ax[0].hist(W.flatten().numpy(), bins=100, color="tab:gray"); ax[0].set(title=f"{PRIMARY}: weight distribution", xlabel="weight", yscale="log")
x = range(len(BITS))
mse = {pc: [float(next(r for r in rows if r["bits"] == b and r["scaling"] == pc)["mse"]) for b in BITS] for pc in ("per-tensor", "per-channel")}
ax[1].bar([i - 0.2 for i in x], mse["per-tensor"], 0.4, label="per-tensor"); ax[1].bar([i + 0.2 for i in x], mse["per-channel"], 0.4, label="per-channel")
ax[1].set_xticks(list(x)); ax[1].set_xticklabels([f"{b}-bit" for b in BITS]); ax[1].set(yscale="log", ylabel="MSE", title=f"Reconstruction MSE of {PRIMARY}"); ax[1].legend()
ax[2].bar(range(len(acc_rows)), [r["test_acc"] for r in acc_rows], color=["k"] + ["tab:blue", "tab:orange"] * 3)
ax[2].set_xticks(range(len(acc_rows))); ax[2].set_xticklabels(["fp32"] + [f"{r['bits']}b\n{r['scaling'][4:]}" for r in acc_rows[1:]], fontsize=8)
ax[2].set(ylabel="test accuracy", title="Accuracy with all weights quantized")
fig.tight_layout(); fig.savefig(RESULTS / "manual_quant.png", dpi=130)
