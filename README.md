# Applied Machine Learning Systems: Computational Cost & Model Architecture

**Student:** Umud Kalbizada  
**Student ID:** 72995  
**Course:** Machine Learning (`CII5SE039CI`), Group 01  
**Institution:** Vistula University (2025/2026)  
**Domain:** Systems-Aware Machine Learning & Edge/TinyML Deployment  

---

## Repository Roadmap

This portfolio covers ten systems-aware ML lab investigations plus an end-to-end individual project:

- **`lab01/` Systems Profiling & Environment Setup:** Baseline classification benchmarks on the Breast Cancer dataset with single-sample latency probes, memory telemetry, and TinyML hardware feasibility.
- **`lab02/` Modular Neural Network from Scratch:** Fully vectorized multi-layer perceptron written from scratch in NumPy with centered numerical gradient validation ($\pm 10^{-5}$) and 50-epoch loss convergence plots.
- **`lab03/` Architectural Topologies & Execution Budgets:** Profiling MLP, CNN, and Patch Vision Transformer on Fashion-MNIST across FLOPs, MACs, inference latency ($b=1$ and $b=128$), and classification accuracy.
- **`lab04/` Industrial Data Engineering Pipeline:** Leakage-free ETL transformation, zero-drop data contracts, duplicate label conflict auditing, and engineered feature benchmarking.
- **[`lab05/`](./lab05/report.md) Frameworks & Automatic Differentiation:** Scalar reverse-mode autograd engine (`Value` graph) validated against PyTorch autograd and central finite differences, `make_moons` speed comparison ($2 \to 8 \to 1$), `torch.fx`/TorchScript inspection, eager vs. traced vs. compiled execution, and non-contiguous tensor overhead (`4096x4096` float32).
- **[`lab06/`](./lab06/report.md) Training Pipelines & Project Proposal:** Reproducible YAML-driven training pipeline with MLflow tracking and exact checkpoint resumption (2-stage CNN, `49,434` params on Fashion-MNIST), `torch.profiler` epoch breakdown, and batch/schedule/optimizer/gradient-accumulation studies.
- **[`lab07/`](./lab07/report.md) Compression — Pruning & Distillation:** Magnitude pruning (global and layer-wise unstructured, 0–95% sparsity; structured L2 filter removal at 10%, 25%, 50%) and knowledge distillation into a ~100k-parameter student on Fashion-MNIST.
- **[`lab08/`](./lab08/report.md) Quantization & Export:** Manual symmetric quantization (`int8`, 4-bit, 2-bit; per-tensor vs. per-channel), PyTorch eager dynamic/static PTQ (`qnnpack`, 500 calibration images), ONNX export and ORT verification, and deployment selection across Cloud, Edge, Mobile, and TinyML.
- **[`lab09/`](./lab09/report.md) Inference Benchmarking, Roofline & Energy:** `FlexCNN` CPU inference study on Apple M1 Pro (8 cores: 6 P, 2 E) covering latency, cold start, batch/thread scaling, empirical roofline ceilings, energy/CO2e estimates, and interleaved PyTorch vs. ONNX Runtime comparisons (`seed=42`, `warmup=10`, `100` reps).
- **[`lab10/`](./lab10/report.md) Deployment & MLOps:** FastAPI REST service (`GET /health`, `POST /predict`, HTTP `400` validation) serving `baseline.onnx` (`3.945 MB`, `ORT_THREADS=1`), `pytest` + accuracy regression checks in GitHub Actions CI (`.github/workflows/lab10-ci.yml`), Locust load testing (`1, 10, 50, 100` concurrency), JSONL request telemetry, and KS/PSI drift alerting.
- **[`project/`](./project/report.md) Individual Project — Compact Azerbaijani Dish Classifier:** 5-class food classifier (`dolma`, `soups`, `kebabs`, `plov`, `pakhlava`) on `ARMammadli/azerbaijani-cuisine` (`324` raw $\to$ `318` pHash-deduplicated images). Compresses a fine-tuned `ResNet-50` teacher into a static INT8 QDQ `MobileNetV2` ONNX student (`2.60 MB`, `3.64 ms` CPU 1t p50) with [`DATA_CARD.md`](./project/DATA_CARD.md), [`MODEL_CARD.md`](./project/MODEL_CARD.md), evaluation plots, and an offline local web demo ([`project/src/app.py`](./project/src/app.py)).

## Systems Performance Summary

| Investigation | Architecture / Scope | Model Footprint | Latency / Metric | Key Insight |
| :--- | :--- | :--- | :--- | :--- |
| **Lab 01** | Logistic Regression | 31 params (~1.08 KB) | 0.033 ms / query | Deployable on low-power ARM Cortex-M |
| **Lab 02** | NumPy MLP | W in [32, 64] | 2.1x backward/forward ratio | Double GEMM workload confirms systems theory |
| **Lab 03** | Dual-Stage CNN | 20,490 params | 89.88% test accuracy | Weight sharing achieves highest parameter efficiency |
| **Lab 04** | Leakage-Free ETL | Adult Census | +0.41% accuracy gain | Domain feature synthesis expands linear boundary |
| **[Lab 05](./lab05/report.md)** | Scalar Autograd vs. PyTorch | `2 -> 8 -> 1` MLP | See `lab05/report.md` | Validates custom autograd and execution/layout costs |
| **[Lab 06](./lab06/report.md)** | 2-Stage CNN + MLflow | 49,434 params | See `lab06/report.md` | Reproducible YAML pipeline with exact checkpoint resume |
| **[Lab 07](./lab07/report.md)** | Pruning + KD (Fashion-MNIST) | 985,866 $\to$ 98,442 params | 92.41% $\to$ 92.15% (KD) / 91.90% (50% pruned) | Structured pruning and KD yield real hardware savings |
| **[Lab 08](./lab08/report.md)** | PTQ + ONNX Export | `baseline.onnx` / pruned / KD | 92.41% / 91.90% / 92.15% (FP32) | Quantization granularity and runtime export trade-offs |
| **[Lab 09](./lab09/report.md)** | `FlexCNN` Roofline & Energy | Apple M1 Pro (CPU) | See `lab09/report.md` | Latency, thread/batch scaling, energy, PyTorch vs. ORT |
| **[Lab 10](./lab10/report.md)** | FastAPI + ORT + CI/CD | `baseline.onnx` (3.945 MB) | 92.41% test acc (10k) | Validated serving, Locust load test, KS/PSI drift alerts |
| **[Project](./project/report.md)** | `MobileNetV2` INT8 QDQ (+KD) | 2.60 MB (2,230,277 params) | 3.64 ms (1t p50), 87.65% ± 3.80% CV | Passes ≤ 5 MB & ≤ 50 ms; -2.29 pp vs. teacher (`ResNet-50`, 89.94%, 93.99 MB, 96.61 ms) |

## Quick Run — Individual Project Demo

Launch the offline browser demo (uploads any dish photo and displays live INT8 ONNX predictions, latency, and evaluation plots):

```bash
python project/src/app.py
# Opens http://127.0.0.1:7860
```
