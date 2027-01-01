import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "lab07" / "src"))
from common import FlexCNN, MEAN, STD, set_seed

SEED = 42
FLIP_FRAC = 0.001
N_EVAL = 2000


def quantize_per_channel_int8(w_np):
    axes = tuple(range(1, w_np.ndim))
    max_abs = np.max(np.abs(w_np), axis=axes, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w_np / scales), -127, 127).astype(np.int8)
    return q, scales


@torch.inference_mode()
def eval_subset(model, X_norm, y_sub, bs=500):
    model.eval()
    correct = 0
    for i in range(0, len(y_sub), bs):
        preds = model(X_norm[i:i + bs]).argmax(dim=1)
        correct += int((preds == y_sub[i:i + bs]).sum().item())
    return correct / len(y_sub)


def main():
    set_seed(SEED)
    ckpt_path = REPO_ROOT / "lab07" / "results" / "checkpoints" / "baseline.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model = FlexCNN(**ck["spec"])
    base_model.load_state_dict(ck["state"])
    base_model.eval()

    data_root = REPO_ROOT / "data"
    te = datasets.FashionMNIST(str(data_root), train=False, download=False)
    idx = np.random.default_rng(SEED).choice(len(te.targets), size=N_EVAL, replace=False)
    X_norm = ((te.data[idx].float() / 255.0 - MEAN) / STD).unsqueeze(1)
    y_sub = te.targets[idx].clone()

    q_weights = {}
    q_state = copy.deepcopy(base_model.state_dict())
    for k, v in base_model.state_dict().items():
        if v.ndim >= 2:
            q, s = quantize_per_channel_int8(v.numpy())
            q_weights[k] = (q, s)
            q_state[k] = torch.from_numpy((q.astype(np.float32) * s).astype(np.float32))
    q_model = FlexCNN(**ck["spec"])
    q_model.load_state_dict(q_state)
    q_clean = eval_subset(q_model, X_norm, y_sub)
    print(f"[INFO] INT8 simulated baseline (n={N_EVAL}) = {q_clean*100:.2f}%", flush=True)

    results = []
    for bit in range(8):
        rng = np.random.default_rng(SEED + bit)
        sd = copy.deepcopy(q_state)
        n_flipped = 0
        mask_val = np.uint8(1 << bit)
        for k, (q, s) in q_weights.items():
            qu8 = q.view(np.uint8).copy().reshape(-1)
            k_flip = max(1, int(round(FLIP_FRAC * qu8.size)))
            sel = rng.choice(qu8.size, size=k_flip, replace=False)
            qu8[sel] ^= mask_val
            n_flipped += k_flip
            qf = qu8.reshape(q.shape).view(np.int8).astype(np.float32) * s
            sd[k] = torch.from_numpy(qf.astype(np.float32))
        m = FlexCNN(**ck["spec"])
        m.load_state_dict(sd)
        acc = eval_subset(m, X_norm, y_sub)
        results.append({
            "bit": bit,
            "role": "sign" if bit == 7 else f"2^{bit}",
            "n_flipped": n_flipped,
            "accuracy": round(acc, 4),
            "drop_pp": round((acc - q_clean) * 100.0, 2),
        })
        print(f"  bit {bit} ({results[-1]['role']:>4}) flipped={n_flipped} -> acc={acc*100:.2f}% ({(acc-q_clean)*100:+.2f} pp)", flush=True)

    out = {
        "model": str(ckpt_path.relative_to(REPO_ROOT)),
        "quantization": "simulated symmetric per-channel int8",
        "flip_fraction": FLIP_FRAC,
        "n_eval": N_EVAL,
        "clean_int8_acc": round(q_clean, 4),
        "bits": results,
    }
    (RESULTS_DIR / "bitflip_metrics.json").write_text(json.dumps(out, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    xs = [r["bit"] for r in results]
    ys = [r["accuracy"] * 100.0 for r in results]
    ax.bar(xs, ys, color=["#2563eb"] * 6 + ["#f59e0b", "#dc2626"])
    ax.axhline(q_clean * 100.0, color="#16a34a", linestyle="--", linewidth=1.5, label=f"Clean INT8 ({q_clean*100:.2f}%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"b{r['bit']}\n({r['role']})" for r in results])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title(f"INT8 Weight Bit-Flip Sensitivity ({FLIP_FRAC*100:.2f}% weights flipped, n={N_EVAL})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.5, f"{y:.1f}%", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "bitflip_sensitivity.png", dpi=150)
    plt.close(fig)
    print("[SUCCESS] Saved bitflip_metrics.json & bitflip_sensitivity.png", flush=True)


if __name__ == "__main__":
    main()
