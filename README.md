# Applied Machine Learning Systems: Computational Cost & Model Architecture

**Student:** Umud Kalbizada  
**Student ID:** 72995  
**Course:** Machine Learning (`CII5SE039CI`), Group 01  
**Institution:** Vistula University (2025/2026)  
**Domain:** Systems-Aware Machine Learning & Edge/TinyML Deployment  

---

## Repository Roadmap

This portfolio covers eleven systems-aware ML lab investigations plus an end-to-end individual project:

- **[`lab01/`](./lab01/report.md) Systems Profiling & Environment Setup:** Baseline classification benchmarks on the Breast Cancer dataset with single-sample latency probes, memory telemetry, and TinyML hardware feasibility.
- **[`lab02/`](./lab02/report.md) Modular Neural Network from Scratch:** Fully vectorized multi-layer perceptron written from scratch in NumPy with centered numerical gradient validation ($\pm 10^{-5}$) and 50-epoch loss convergence plots.
- **[`lab03/`](./lab03/report.md) Architectural Topologies & Execution Budgets:** Profiling MLP, CNN, and Patch Vision Transformer on Fashion-MNIST across FLOPs, MACs, inference latency ($b=1$ and $b=128$), and classification accuracy.
- **[`lab04/`](./lab04/report.md) Industrial Data Engineering Pipeline:** Leakage-free ETL transformation, zero-drop data contracts, duplicate label conflict auditing, and engineered feature benchmarking.
- **[`lab05/`](./lab05/report.md) Frameworks & Automatic Differentiation:** Scalar reverse-mode autograd engine (`Value` graph) validated against PyTorch autograd and central finite differences, `make_moons` speed comparison ($2 \to 8 \to 1$), `torch.fx`/TorchScript inspection, eager vs. traced vs. compiled execution, and non-contiguous tensor overhead (`4096x4096` float32).
- **[`lab06/`](./lab06/report.md) Training Pipelines & Project Proposal:** Reproducible YAML-driven training pipeline with MLflow tracking and exact checkpoint resumption (2-stage CNN, `49,434` params on Fashion-MNIST), `torch.profiler` epoch breakdown, and batch/schedule/optimizer/gradient-accumulation studies.
- **[`lab07/`](./lab07/report.md) Compression — Pruning & Distillation:** Magnitude pruning (global and layer-wise unstructured, 0–95% sparsity; structured L2 filter removal at 10%, 25%, 50%) and knowledge distillation into a ~100k-parameter student on Fashion-MNIST.
- **[`lab08/`](./lab08/report.md) Quantization & Export:** Manual symmetric quantization (`int8`, 4-bit, 2-bit; per-tensor vs. per-channel), PyTorch eager dynamic/static PTQ (`qnnpack`, 500 calibration images), ONNX export and ORT verification, and deployment selection across Cloud, Edge, Mobile, and TinyML.
- **[`lab09/`](./lab09/report.md) Inference Benchmarking, Roofline & Energy:** `FlexCNN` CPU inference study on Apple M1 Pro (`6P+2E` cores) covering latency, thread/batch scaling, empirical roofline ceilings (`1,954.62 GFLOP/s` matmul peak, `129.53 GB/s` DRAM, ridge `15.09 FLOP/byte`), CodeCarbon energy/CO₂e estimates (`cpu_load` fallback), and 10-round interleaved PyTorch vs. ONNX Runtime benchmarking.
- **[`lab10/`](./lab10/report.md) Deployment & MLOps:** FastAPI REST service (`GET /health`, `POST /predict`, HTTP `400` validation) serving `baseline.onnx` (`3.945 MB`, `ORT_THREADS=1`), `pytest` + accuracy regression checks in GitHub Actions CI (`.github/workflows/lab10-ci.yml`), Locust load testing (`1, 10, 50, 100` concurrency), JSONL request telemetry, and KS/PSI drift alerting.
- **[`lab11/`](./lab11/report.md) Robustness Audit & Project Hardening:** Audited 5-fold OOF MobileNetV2 (+KD, `n=318`) across Gaussian noise/blur, brightness, JPEG, per-class metrics, confidence calibration, and image-stat slices (`project_audit.py`), then applied dual-view corruption-invariance KD + class weighting (`pow=0.65`) + label smoothing (`0.05`) in `project_harden.py` with apples-to-apples static INT8 QDQ ONNX evaluation, [`model_card.md`](lab11/model_card.md), and [`report.md`](lab11/report.md) (staged in `lab11/results/`, leaving `project/` untouched).
- **[`project/`](./project/report.md) Individual Project — Compact Azerbaijani Dish Classifier:** 5-class food classifier (`dolma`, `soups`, `kebabs`, `plov`, `pakhlava`) on `ARMammadli/azerbaijani-cuisine` (`324` raw $\to$ `318` pHash-deduplicated images). Compresses a fine-tuned `ResNet-50` teacher into a static INT8 QDQ `MobileNetV2` ONNX student (`2.60 MB`, `3.64 ms` CPU 1t p50) with [`data_card.md`](./project/data_card.md), [`model_card.md`](./project/model_card.md), evaluation plots, and an offline local web demo ([`project/src/app.py`](./project/src/app.py)).

## Systems Performance Summary

| Investigation | Architecture / Scope | Model Footprint | Latency / Metric | Key Insight |
| :--- | :--- | :--- | :--- | :--- |
| **[Lab 01](./lab01/report.md)** | LR + Random Forest (100 trees) | 1.08 KB (LR) / 284.09 KB (RF) | 0.021 ms (LR, 0.9415) / 0.998 ms (RF, 0.9357) | LR fits TinyML size (<= 100 KB); RF exceeds it |
| **[Lab 02](./lab02/report.md)** | NumPy MLP (`tanh` + softmax) | `W` in `[32, 64]` | 1.02x bwd/fwd (97.41% peak acc) | All 12 finite-diff checks `< 1e-6`; `lr` dominates 50-ep convergence |
| **[Lab 03](./lab03/report.md)** | Hierarchical CNN (`UmudConvClassifier`) | 49,434 params (3.71 MFLOPs) | 0.228 ms (`b=1`), 87.32% test acc (5 ep) | Weight sharing beats MLP/ViT on parameter efficiency |
| **[Lab 04](./lab04/report.md)** | Leakage-Free ETL (UCI Adult) | 48,842 rows, 14 features | 85.39% → 85.66% (+0.27 pp acc, +0.79 pp F1) | Train-only fitting + `capital_net` / `hours_per_age` |
| **[Lab 05](./lab05/report.md)** | Scalar Autograd vs. PyTorch | `2 -> 8 -> 1` MLP (`make_moons`) | 50.94 s vs. 0.0172 s (97.5% acc) | `torch.compile` 1.58x on fused ops; `x.t()` add 7.46x slower |
| **[Lab 06](./lab06/report.md)** | 2-Stage CNN + MLflow | 49,434 params (977 MB RSS) | 91.40% test acc, 18.7 s/ep | 1 worker cuts data wait 15.2% → 0.9%; exact resume (0 diff) |
| **[Lab 07](./lab07/report.md)** | Pruning + KD (Fashion-MNIST) | 985,866 → 98,442 (KD) / 474,122 (50% pruned) | 92.41% → 92.15% (KD) / 91.90% (pruned) | Structured pruning and KD yield real hardware savings |
| **[Lab 08](./lab08/report.md)** | PTQ (`qnnpack`) + ONNX | 3.947 → 0.107 MB (student INT8, 37x smaller) | 92.43% base INT8; 92.15% student (0.088 ms ORT FP32 b=1) | Per-channel cuts MSE ~5.5x; static INT8 1.53x–2.27x faster (b=128) |
| **[Lab 09](./lab09/report.md)** | `FlexCNN` Roofline & Energy | Apple M1 Pro (~16.69 MFLOPs/sample) | ORT 0.308 ms (`b=1, 1t`) / 12.78 ms (`b=128, 4t`, 10,014 sps); 1.11×–1.39× vs. PT | 1,954.6 GFLOP/s peak, 129.5 GB/s DRAM (1.8%–3.6% util.); 2.46× train/infer energy (~13.5 passes break-even) |
| **[Lab 10](./lab10/report.md)** | FastAPI + ORT + CI/CD | `baseline.onnx` (3.945 MB) | 92.41% test acc (10k; gate ≥ 90.41%) | Validated serving, Locust load test, KS/PSI drift alerts |
| [Lab 11](lab11/) | MobileNetV2 INT8 QDQ (hardened, 5-fold `s42`) | 2.60 MB (staged in `lab11/results/`) | 4.82 ms (1t p50; base 4.76 ms); clean 88.05% (-0.31 pp) | Passes <= 5 MB & <= 50 ms; noise 0.20 +8.81 pp (77.04% -> 85.85%), mean 12-corr +1.57 pp, bright 1.50 -1.26 pp |
| **[Project](./project/report.md)** | `MobileNetV2` INT8 QDQ (+KD) | 2.60 MB (2,230,277 params) | 3.64 ms (1t p50), 87.65% ± 3.80% CV | Passes ≤ 5 MB & ≤ 50 ms; -2.29 pp vs. teacher (`ResNet-50`, 89.94%, 93.99 MB, 96.61 ms) |

## Quick Run — Individual Project Demo

Launch the offline browser demo (uploads any dish photo and displays live INT8 ONNX predictions, latency, and evaluation plots):

```bash
python project/src/app.py
# Opens http://127.0.0.1:7860
```

## Environment Note

All labs ran in an isolated Python `3.11.8` Conda environment (`mlsys`) on macOS `27.0.1` ARM64. Because modern ARM64 builds differ from the manual's 2024 baseline pins, `requirements.txt` pins the verified versions used across Labs 01-11 and Lab 10 CI (per-lab runtime versions are recorded in each lab's `results/versions.txt`).
