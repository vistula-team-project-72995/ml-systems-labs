# Lab 3: Architectural Topologies and Compute Cost Trade-Offs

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
| MLP | `UmudDenseNetwork` | 219,250 | 0.836 | 219,600 | 0.439 | 0.0482 | 0.0486 | 0.2873 | 661.7 | 88.01% |
| CNN | `UmudConvClassifier` | 49,434 | 0.189 | 1,853,280 | 3.707 | 0.2279 | 0.2866 | 9.9169 | 867.5 | 87.32% |
| ViT | `UmudPatchTransformer` | 71,946 | 0.275 | 595,584 | 1.191 | 0.5476 | 0.6108 | 12.9786 | 890.5 | 86.13% |

Notes on profiler counts: `FLOPs = 2 x MACs` converts fused multiply-accumulate counts reported by `thop` into floating-point ops; all numbers above match `results/system_benchmark_metrics.json` directly from the current `src/topologies/` implementations.

## 4. Three Conclusions
1. **Convolutional weight sharing maximizes parameter efficiency:** `CNN` (`UmudConvClassifier`) uses only `49,434` parameters (4.44x fewer than `UmudDenseNetwork` at `219,250`), while `MLP` reached the highest 5-epoch Fashion-MNIST test accuracy (`88.01%`).
2. **FLOPs alone mispredict CPU wall-clock latency:** At `b=1`, `UmudPatchTransformer` incurs `0.32x` the THOP FLOPs of `UmudConvClassifier` yet `2.40x` the single-sample latency (`0.5476 ms` vs. `0.2279 ms`), reflecting attention projection, normalization, and memory-layout dispatch overhead; `MLP` is fastest at `b=1` (`0.0482 ms`).
3. **Training-from-scratch inductive bias matters for small image budgets:** Without large-scale pre-training, the patch Transformer trails the spatial inductive bias of convolutions over a 5-epoch CPU budget while carrying higher deployment latency.
