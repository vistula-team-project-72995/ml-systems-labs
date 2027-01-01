# Lab 3: Architectures and Their Costs

## Goal

Compare exact-spec MLP, CNN, and patch-based Attention architectures on Fashion-MNIST using `torchinfo` parameter counts, hand-calculated vs. `thop.profile` FLOPs, CPU batch-1 and batch-128 median latency, and 5-epoch test accuracy.

## Method

- **Data and split:** `torchvision.datasets.FashionMNIST` with `ToTensor()` and `Normalize((0.2860,), (0.3530,))`; 60k official train split into `55,000` train / `5,000` validation (`seed=42`), official `10,000` test, batch size `128`.
- **Exact manual models:**
  - **MLP:** `Flatten(784) -> Linear(256) -> ReLU -> Linear(128) -> ReLU -> Linear(10)`
  - **CNN:** `Conv2d(1,16,3,padding=1) -> ReLU -> MaxPool2 -> Conv2d(16,32,3,padding=1) -> ReLU -> MaxPool2 -> Flatten -> Linear(1568,10)`
  - **Attention:** 16 patches (`7x7`) -> `Linear(49,64)` -> 2x `TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128)` -> mean pool -> `Linear(64,10)`
- **Profiling and training:** All 4 seeds set to `42`. Parameter counts via `torchinfo.summary`; FLOPs compared between Ch. 4 hand formulas (`2*in*out`, `2*K^2*Cin*Cout*H*W`, attention QKV/scores/AV/out/FFN) and `thop.profile` MACs (`2x` for FLOPs). Latency measured on CPU (1 warm-up; median of `100` runs at batch `1`, `20` runs at batch `128`). Trained 5 epochs with Adam (`lr=1e-3`). Versions in `results/versions.txt`.
- **Lab 6 compatibility note:** Legacy `src/benchmark_topologies.py` (`UmudConvClassifier`, 49,434 params) is retained as a historical record of the `UmudConvClassifier` architecture defined locally in `lab06/src/pipeline.py`.

## Results

| Model | Params | 1-Layer Hand FLOPs | Full Hand FLOPs | `thop` MACs / 2x FLOPs | Lat b=1 (ms) | Lat b=128 (ms) | Val Acc | Test Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MLP | 235,146 | 401,408 (`Linear(784->256)`) | 469,504 | 234,752 / 469,504 | 0.0285 | 0.1061 | 0.8836 | 0.8772 |
| CNN | 20,490 | 225,792 (`Conv2d(1->16,3x3)`) | 2,063,488 | 1,031,744 / 2,063,488 | 0.2273 | 4.7773 | 0.8996 | 0.8933 |
| Attention | 70,794 | 1,114,112 (`1 EncLayer (QKV+attn+out+FFN)`) | 2,329,856 | 591,488 / 1,182,976 | 0.4653 | 6.0080 | 0.8436 | 0.8366 |

Plots saved to `results/accuracy_vs_params.png` and `results/accuracy_vs_latency.png`.

## Three Conclusions in My Own Words

1. **Why hand-calculated FLOPs differ from `thop.profile`:** `thop` reports multiply-accumulates (MACs, roughly half of FLOPs) and skips unhooked ops inside `nn.MultiheadAttention` (`QK^T`, `AV`), `Softmax`, `LayerNorm`, `ReLU`, and `MaxPool2d`. For MLP and CNN the `2x thop` figure closely tracks the hand formula, whereas Attention shows a large gap because `thop` misses scaled dot-product attention and projection internals.
2. **Spatial weight sharing makes CNN the most cost-effective model:** **CNN** has the smallest parameter count (`20,490`) while **CNN** achieved the highest 5-epoch accuracy (`0.8933`). Reusing small `3x3` kernels across local receptive fields preserves spatial locality and keeps both parameter memory footprint and cache misses low compared with dense `784->256` MLP matrices.
3. **Access patterns explain why FLOPs alone do not predict latency:** Sequential MLP layers stream large weight matrices from memory once per forward pass (memory-bound at batch `1`), CNNs exhibit strong spatial locality with high arithmetic reuse inside conv kernels, and Attention adds multiple small kernel launches plus transpose/softmax passes (`O(seq^2)` attention access), hurting batch-`1` latency despite fewer parameters than the MLP.
