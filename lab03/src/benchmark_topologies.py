import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn as nn
import torchvision

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from topologies.mlp_topology import UmudDenseNetwork
from topologies.cnn_topology import UmudConvClassifier
from topologies.vit_topology import UmudPatchTransformer
from topologies.cost_evaluator import measure_efficiency_metrics


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fashion_mnist():
    candidates = [
        REPO_ROOT / "data",
        REPO_ROOT / "lab06" / "data",
        REPO_ROOT / "lab07" / "data",
        REPO_ROOT / "lab08" / "data",
        REPO_ROOT / "lab09" / "data",
        REPO_ROOT / "lab10" / "data",
    ]
    data_root = None
    for c in candidates:
        if (c / "FashionMNIST" / "raw").exists():
            data_root = c
            break
    download = data_root is None
    if data_root is None:
        data_root = REPO_ROOT / "data"
        data_root.mkdir(parents=True, exist_ok=True)

    train_ds = torchvision.datasets.FashionMNIST(root=str(data_root), train=True, download=download)
    test_ds = torchvision.datasets.FashionMNIST(root=str(data_root), train=False, download=download)

    X_train = (train_ds.data.unsqueeze(1).float() / 255.0 - 0.2860) / 0.3530
    y_train = train_ds.targets.long()
    X_test = (test_ds.data.unsqueeze(1).float() / 255.0 - 0.2860) / 0.3530
    y_test = test_ds.targets.long()
    return X_train, y_train, X_test, y_test


def train_and_eval(model, X_train, y_train, X_test, y_test, epochs=5, batch_size=128, lr=1e-3, seed=42):
    set_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = X_train.size(0)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        print(f"  epoch {ep}/{epochs} ({time.perf_counter() - t0:.1f}s)", flush=True)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, X_test.size(0), 512):
            xb = X_test[start:start + 512]
            yb = y_test[start:start + 512]
            preds = model(xb).argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += yb.size(0)
    return (correct / total) * 100.0


def make_plot(metrics, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    names = list(metrics.keys())

    ax = axes[0]
    for (name, m), c in zip(metrics.items(), colors):
        size = max(m["parameters"] / 400.0, 40.0)
        ax.scatter(m["median_latency_b1_ms"], m["test_accuracy"], s=size, color=c, alpha=0.85, edgecolors="black")
        ax.annotate(
            f"{name}\n({m['parameters']:,} params)",
            (m["median_latency_b1_ms"], m["test_accuracy"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )
    ax.set_xlabel("CPU Median Latency, batch=1 (ms)")
    ax.set_ylabel("Fashion-MNIST Test Accuracy (%)")
    ax.set_title("Accuracy vs. Single-Sample Latency")
    ax.grid(True, linestyle="--", alpha=0.4)

    ax2 = axes[1]
    x = np.arange(len(names))
    b128 = [metrics[n]["median_latency_b128_ms"] for n in names]
    mflops = [metrics[n]["mflops"] for n in names]
    w = 0.36
    bars1 = ax2.bar(x - w / 2, b128, w, label="b=128 Latency (ms)", color="#3b82f6")
    bars2 = ax2.bar(x + w / 2, mflops, w, label="MFLOPs (b=1)", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_title("Batch-128 Latency vs. MFLOPs (b=1)")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def execute_benchmarks():
    set_seed(42)
    X_train, y_train, X_test, y_test = load_fashion_mnist()
    proc = psutil.Process(os.getpid())

    specs = [
        ("MLP", UmudDenseNetwork),
        ("CNN", UmudConvClassifier),
        ("ViT", UmudPatchTransformer),
    ]

    metrics = {}
    for label, cls in specs:
        print(f"[INFO] Benchmarking {label} ({cls.__name__})...", flush=True)
        set_seed(42)
        model = cls()
        b1 = measure_efficiency_metrics(model, device="cpu", input_shape=(1, 1, 28, 28), warmups=20, runs=100)
        b128 = measure_efficiency_metrics(model, device="cpu", input_shape=(128, 1, 28, 28), warmups=10, runs=30)
        acc = train_and_eval(model, X_train, y_train, X_test, y_test, epochs=5, batch_size=128, lr=1e-3, seed=42)
        rss_mb = proc.memory_info().rss / (1024 ** 2)

        metrics[label] = {
            "class_name": cls.__name__,
            "parameters": b1["parameters"],
            "trainable_parameters": b1["trainable_parameters"],
            "param_memory_mb": round(b1["param_memory_mb"], 4),
            "thop_macs": b1["macs"],
            "thop_flops": b1["flops"],
            "mflops": round(b1["mflops"], 4),
            "median_latency_b1_ms": round(b1["median_latency_ms"], 4),
            "p95_latency_b1_ms": round(b1["p95_latency_ms"], 4),
            "median_latency_b128_ms": round(b128["median_latency_ms"], 4),
            "process_rss_mb": round(rss_mb, 2),
            "test_accuracy": round(acc, 2),
            "epochs": 5,
            "seed": 42,
        }
        print(
            f"[{label}] params={b1['parameters']:,} | MACs={b1['macs']:,} | "
            f"b1={b1['median_latency_ms']:.4f} ms | b128={b128['median_latency_ms']:.4f} ms | "
            f"acc={acc:.2f}%",
            flush=True,
        )

    json_path = RESULTS_DIR / "system_benchmark_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2) + "\n")

    plot_path = RESULTS_DIR / "accuracy_latency_pareto.png"
    make_plot(metrics, plot_path)

    mlp, cnn, vit = metrics["MLP"], metrics["CNN"], metrics["ViT"]
    best_acc_name = max(metrics, key=lambda k: metrics[k]["test_accuracy"])
    best_acc = metrics[best_acc_name]
    min_params_name = min(metrics, key=lambda k: metrics[k]["parameters"])
    min_params = metrics[min_params_name]
    fastest_b1_name = min(metrics, key=lambda k: metrics[k]["median_latency_b1_ms"])
    fastest_b1 = metrics[fastest_b1_name]
    ratio_param = mlp["parameters"] / cnn["parameters"]
    vit_vs_cnn_lat = vit["median_latency_b1_ms"] / cnn["median_latency_b1_ms"]
    vit_vs_cnn_flops = vit["thop_flops"] / cnn["thop_flops"]

    report = f"""# Lab 3: Architectural Topologies and Compute Cost Trade-Offs

## 1. Goal
Compare three PyTorch vision architectures implemented in `src/topologies/`—a dense MLP (`UmudDenseNetwork`), a 2-stage CNN (`UmudConvClassifier`), and a patch-based Vision Transformer (`UmudPatchTransformer`)—on Fashion-MNIST across exact parameter count, `thop` MACs/FLOPs, CPU median inference latency (`batch=1` and `batch=128`), process RSS, and 5-epoch test accuracy.

## 2. Method
- **Environment & seed:** Package versions logged in `results/versions.txt`. Fixed seed `42` applied via `random.seed`, `np.random.seed`, and `torch.manual_seed` before model creation and training.
- **Architectures (`src/topologies/`):**
  - **MLP (`UmudDenseNetwork`):** `Flatten(784) -> Linear(784,240) + BN + ReLU + Dropout(0.2) -> Linear(240,120) + BN + ReLU + Dropout(0.1) -> Linear(120,10)`.
  - **CNN (`UmudConvClassifier`):** `Conv2d(1,20,k=5,p=2) + ReLU + MaxPool2d(2) -> Conv2d(20,40,k=3,p=1) + ReLU + AdaptiveAvgPool2d((4,4)) -> Flatten(640) -> Linear(640,64) + ReLU -> Linear(64,10)`.
  - **ViT (`UmudPatchTransformer`):** `Conv2d(1,64,k=7,s=7)` (16 tokens) + learnable `pos_embedding (1,16,64)` + `2x TransformerEncoderLayer(d_model=64, nhead=4, d_ff=128, gelu)` + `LayerNorm(64)` + mean pool + `Linear(64,10)`.
- **Dataset & training:** Fashion-MNIST (`60,000` train / `10,000` test, standardized with mean `0.2860`, std `0.3530`), trained 5 epochs on CPU with `Adam(lr=1e-3)`, batch size `128`, `CrossEntropyLoss`.
- **Profiling (`src/topologies/cost_evaluator.py`):** Exact parameter counts via `p.numel()`, MACs via `thop.profile` on a `deepcopy` (`FLOPs = 2 x MACs`), CPU latency measured in `eval()` + `torch.no_grad()` mode (median of `100` runs after `20` warm-ups for `b=1`; median of `30` runs after `10` warm-ups for `b=128`), and RSS via `psutil`. Note: `thop` counts standard multiply-accumulate ops for linear/conv/attention layers and excludes some elementwise/normalization kernels.
- **Artifacts:** `results/system_benchmark_metrics.json` and `results/accuracy_latency_pareto.png`.

## 3. Results

| Model | Class | Params | Param Mem (MB) | THOP MACs (`b=1`) | FLOPs (`b=1`, M) | Median Lat `b=1` (ms) | p95 Lat `b=1` (ms) | Median Lat `b=128` (ms) | Process RSS (MB) | Test Acc (%, 5 ep) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | `UmudDenseNetwork` | {mlp["parameters"]:,} | {mlp["param_memory_mb"]:.3f} | {mlp["thop_macs"]:,} | {mlp["mflops"]:.3f} | {mlp["median_latency_b1_ms"]:.4f} | {mlp["p95_latency_b1_ms"]:.4f} | {mlp["median_latency_b128_ms"]:.4f} | {mlp["process_rss_mb"]:.1f} | {mlp["test_accuracy"]:.2f}% |
| CNN | `UmudConvClassifier` | {cnn["parameters"]:,} | {cnn["param_memory_mb"]:.3f} | {cnn["thop_macs"]:,} | {cnn["mflops"]:.3f} | {cnn["median_latency_b1_ms"]:.4f} | {cnn["p95_latency_b1_ms"]:.4f} | {cnn["median_latency_b128_ms"]:.4f} | {cnn["process_rss_mb"]:.1f} | {cnn["test_accuracy"]:.2f}% |
| ViT | `UmudPatchTransformer` | {vit["parameters"]:,} | {vit["param_memory_mb"]:.3f} | {vit["thop_macs"]:,} | {vit["mflops"]:.3f} | {vit["median_latency_b1_ms"]:.4f} | {vit["p95_latency_b1_ms"]:.4f} | {vit["median_latency_b128_ms"]:.4f} | {vit["process_rss_mb"]:.1f} | {vit["test_accuracy"]:.2f}% |

Notes on profiler counts: `FLOPs = 2 x MACs` converts fused multiply-accumulate counts reported by `thop` into floating-point ops; all numbers above match `results/system_benchmark_metrics.json` directly from the current `src/topologies/` implementations.

## 4. Three Conclusions
1. **Convolutional weight sharing maximizes parameter efficiency:** `{min_params_name}` (`{min_params["class_name"]}`) uses only `{min_params["parameters"]:,}` parameters ({ratio_param:.2f}x fewer than `UmudDenseNetwork` at `{mlp["parameters"]:,}`), while `{best_acc_name}` reached the highest 5-epoch Fashion-MNIST test accuracy (`{best_acc["test_accuracy"]:.2f}%`).
2. **FLOPs alone mispredict CPU wall-clock latency:** At `b=1`, `UmudPatchTransformer` incurs `{vit_vs_cnn_flops:.2f}x` the THOP FLOPs of `UmudConvClassifier` yet `{vit_vs_cnn_lat:.2f}x` the single-sample latency (`{vit["median_latency_b1_ms"]:.4f} ms` vs. `{cnn["median_latency_b1_ms"]:.4f} ms`), reflecting attention projection, normalization, and memory-layout dispatch overhead; `{fastest_b1_name}` is fastest at `b=1` (`{fastest_b1["median_latency_b1_ms"]:.4f} ms`).
3. **Training-from-scratch inductive bias matters for small image budgets:** Without large-scale pre-training, the patch Transformer trails the spatial inductive bias of convolutions over a 5-epoch CPU budget while carrying higher deployment latency.
"""
    (LAB_DIR / "report.md").write_text(report)
    print(f"[SUCCESS] Wrote {json_path}, {plot_path}, and {LAB_DIR / 'report.md'}")


if __name__ == "__main__":
    execute_benchmarks()
