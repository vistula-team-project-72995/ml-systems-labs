import copy
import json
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = LAB_DIR.parent / "data"
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ManualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class ManualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


class ManualAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        p = x.unfold(2, 7, 7).unfold(3, 7, 7).contiguous().view(x.size(0), 16, 49)
        h = self.encoder(self.patch_proj(p))
        return self.head(h.mean(dim=1))

def time_cpu_ms(model, bs, reps):
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(bs, 1, 28, 28)
    ts = []
    with torch.inference_mode():
        m(x)
        for _ in range(reps):
            t0 = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ts), 4)


def run_benchmark():
    set_all_seeds(42)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full_tr = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=True, transform=tf)
    test_ds = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=True, transform=tf)
    g = torch.Generator().manual_seed(42)
    tr_ds, va_ds = random_split(full_tr, [55000, 5000], generator=g)
    tr_dl = DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=0, generator=g)
    va_dl = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0)
    te_dl = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    hand = {
        "MLP": {"layer": "Linear(784->256)", "layer_flops": 2 * 784 * 256, "model_flops": 2 * (784 * 256 + 256 * 128 + 128 * 10)},
        "CNN": {"layer": "Conv2d(1->16,3x3)", "layer_flops": 2 * 3 * 3 * 1 * 16 * 28 * 28, "model_flops": 2 * (9 * 16 * 784 + 9 * 16 * 32 * 196 + 1568 * 10)},
        "Attention": {"layer": "1 EncLayer (QKV+attn+out+FFN)", "layer_flops": 2 * 16 * 64 * 192 + 4 * 256 * 64 + 2 * 16 * 64 * 64 + 4 * 16 * 64 * 128,
                      "model_flops": 2 * 16 * 49 * 64 + 2 * (2 * 16 * 64 * 192 + 4 * 256 * 64 + 2 * 16 * 64 * 64 + 4 * 16 * 64 * 128) + 2 * 64 * 10},
    }
    models = {"MLP": ManualMLP, "CNN": ManualCNN, "Attention": ManualAttention}
    out = {"seed": 42, "split": "55000/5000/10000", "models": {}}

    for name, cls in models.items():
        set_all_seeds(42)
        m = cls()
        ti_params = int(summary(m, input_size=(1, 1, 28, 28), verbose=0).total_params)
        thop_macs, _ = profile(copy.deepcopy(m), inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
        lat1 = time_cpu_ms(m, 1, 100)
        lat128 = time_cpu_ms(m, 128, 20)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        for ep in range(5):
            m.train()
            for xb, yb in tr_dl:
                opt.zero_grad(set_to_none=True)
                loss_fn(m(xb), yb).backward()
                opt.step()
            print(f"[{name}] epoch {ep+1}/5 done", flush=True)
        m.eval()
        def eval_acc(dl):
            ok = tot = 0
            with torch.inference_mode():
                for xb, yb in dl:
                    ok += (m(xb).argmax(1) == yb).sum().item(); tot += len(yb)
            return round(ok / tot, 4)
        va_acc, te_acc = eval_acc(va_dl), eval_acc(te_dl)
        out["models"][name] = {
            "params_torchinfo": ti_params, "thop_macs": int(thop_macs),
            "thop_2x_flops": int(2 * thop_macs), "hand_layer": hand[name]["layer"],
            "hand_layer_flops": hand[name]["layer_flops"], "hand_model_flops": hand[name]["model_flops"],
            "lat_b1_ms": lat1, "lat_b128_ms": lat128, "val_acc": va_acc, "test_acc": te_acc,
        }
        print(f"DONE {name}: params={ti_params:,} thop_macs={int(thop_macs):,} b1={lat1}ms b128={lat128}ms test={te_acc}", flush=True)
    return out

def save_outputs(out):
    (RESULTS_DIR / "manual_lab03_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    names = list(out["models"].keys())
    ms = out["models"]

    for fname, xkey, xlabel, title in [
        ("accuracy_vs_params.png", "params_torchinfo", "Parameters (torchinfo)", "Lab 3: Test Accuracy vs. Parameters"),
        ("accuracy_vs_latency.png", "lat_b1_ms", "CPU Batch-1 Median Latency (ms)", "Lab 3: Test Accuracy vs. Batch-1 Latency"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for n in names:
            ax.scatter(ms[n][xkey], ms[n]["test_acc"] * 100, s=110)
            ax.annotate(n, (ms[n][xkey], ms[n]["test_acc"] * 100), xytext=(7, 5), textcoords="offset points")
        ax.set_xlabel(xlabel); ax.set_ylabel("Test Accuracy (%)"); ax.set_title(title); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(RESULTS_DIR / fname, dpi=150); plt.close(fig)

    rows = "\n".join(
        f"| {n} | {ms[n]['params_torchinfo']:,} | {ms[n]['hand_layer_flops']:,} (`{ms[n]['hand_layer']}`) | "
        f"{ms[n]['hand_model_flops']:,} | {ms[n]['thop_macs']:,} / {ms[n]['thop_2x_flops']:,} | "
        f"{ms[n]['lat_b1_ms']:.4f} | {ms[n]['lat_b128_ms']:.4f} | {ms[n]['val_acc']:.4f} | {ms[n]['test_acc']:.4f} |"
        for n in names
    )
    best_acc = max(names, key=lambda n: ms[n]["test_acc"])
    min_p = min(names, key=lambda n: ms[n]["params_torchinfo"])
    report = f"""# Lab 3: Architectures and Their Costs

## Goal

Compare exact-spec MLP, CNN, and patch-based Attention architectures on Fashion-MNIST using `torchinfo` parameter counts, hand-calculated vs. `thop.profile` FLOPs, CPU batch-1 and batch-128 median latency, and 5-epoch test accuracy.

## Method

- **Data and split:** `torchvision.datasets.FashionMNIST` with `ToTensor()` and `Normalize((0.2860,), (0.3530,))`; 60k official train split into `55,000` train / `5,000` validation (`seed=42`), official `10,000` test, batch size `128`.
- **Exact manual models:**
  - **MLP:** `Flatten(784) -> Linear(256) -> ReLU -> Linear(128) -> ReLU -> Linear(10)`
  - **CNN:** `Conv2d(1,16,3,padding=1) -> ReLU -> MaxPool2 -> Conv2d(16,32,3,padding=1) -> ReLU -> MaxPool2 -> Flatten -> Linear(1568,10)`
  - **Attention:** 16 patches (`7x7`) -> `Linear(49,64)` -> 2x `TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128)` -> mean pool -> `Linear(64,10)`
- **Profiling and training:** All 4 seeds set to `42`. Parameter counts via `torchinfo.summary`; FLOPs compared between Ch. 4 hand formulas (`2*in*out`, `2*K^2*Cin*Cout*H*W`, attention QKV/scores/AV/out/FFN) and `thop.profile` MACs (`2x` for FLOPs). Latency measured on CPU (1 warm-up; median of `100` runs at batch `1`, `20` runs at batch `128`). Trained 5 epochs with Adam (`lr=1e-3`). Versions in `results/versions.txt`.
- **Lab 6 compatibility note:** Legacy `src/benchmark_topologies.py` (`UmudConvClassifier`, 49,434 params) is retained strictly because Lab 6 scripts import it.

## Results

| Model | Params | 1-Layer Hand FLOPs | Full Hand FLOPs | `thop` MACs / 2x FLOPs | Lat b=1 (ms) | Lat b=128 (ms) | Val Acc | Test Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows}

Plots saved to `results/accuracy_vs_params.png` and `results/accuracy_vs_latency.png`.

## Three Conclusions in My Own Words

1. **Why hand-calculated FLOPs differ from `thop.profile`:** `thop` reports multiply-accumulates (MACs, roughly half of FLOPs) and skips unhooked ops inside `nn.MultiheadAttention` (`QK^T`, `AV`), `Softmax`, `LayerNorm`, `ReLU`, and `MaxPool2d`. For MLP and CNN the `2x thop` figure closely tracks the hand formula, whereas Attention shows a large gap because `thop` misses scaled dot-product attention and projection internals.
2. **Spatial weight sharing makes CNN the most cost-effective model:** **{min_p}** has the smallest parameter count (`{ms[min_p]['params_torchinfo']:,}`) while **{best_acc}** achieved the highest 5-epoch accuracy (`{ms[best_acc]['test_acc']:.4f}`). Reusing small `3x3` kernels across local receptive fields preserves spatial locality and keeps both parameter memory footprint and cache misses low compared with dense `784->256` MLP matrices.
3. **Access patterns explain why FLOPs alone do not predict latency:** Sequential MLP layers stream large weight matrices from memory once per forward pass (memory-bound at batch `1`), CNNs exhibit strong spatial locality with high arithmetic reuse inside conv kernels, and Attention adds multiple small kernel launches plus transpose/softmax passes (`O(seq^2)` attention access), hurting batch-`1` latency despite fewer parameters than the MLP.
"""
    (LAB_DIR / "report.md").write_text(report, encoding="utf-8")
    print("Wrote lab03/report.md + both PNG plots.")


if __name__ == "__main__":
    save_outputs(run_benchmark())
