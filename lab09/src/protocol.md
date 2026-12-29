# Lab 9 Benchmark Protocol — Machine Learning [CII5SE039CI]

Written and frozen **before** collecting benchmark measurements (Reddi, *Introduction to Machine Learning Systems*, Ch. 12 §12.4 checklist).

## 1. Problem & Workload Definition (Ch. 12.4)
- **Primary workload:** Single-sample (`batch_size = 1`, FP32) inference of the Lab 7/8 Fashion-MNIST CNN (`FlexCNN`, checkpoint `lab07/results/checkpoints/baseline.pt`, ONNX export `lab08/results/onnx/baseline.onnx`).
- **Secondary workloads:**
  - Batch-size scaling sweep: `[1, 2, 4, 8, 16, 32, 64, 128]`
  - CPU-thread scaling sweep: `[1, 2, 4, 8]` (on this 8-core CPU, `max = 8`) at `B=1` and `B=128`
  - Roofline microbenchmarks: FP32 matrix multiplication `n in [128, 256, 512, 1024, 2048]` and FP32 element-wise add (`N = 16,000,000`, 192 MB DRAM-resident; plus `N = 1,000,000` cache-scale reference)
  - Energy/carbon estimation: 1 full training epoch on Fashion-MNIST CPU + inference over the 10,000-image test set
  - Runtime comparison: PyTorch vs. ONNX Runtime (CPU only)

## 2. Metrics & Granularity
- **Latency:** Wall-clock time per forward pass in ms via `time.perf_counter_ns()`; report **p50 (median), p95, p99**, plus mean, std, IQR, min, max, CV.
- **Throughput:** `batch_size / (p50_ms / 1000.0)` samples/s.
- **Roofline:** Matmul FLOP/s = `2 * n^3 / time`; element-wise add bandwidth = `3 * 4 * N / time` (bytes/s); arithmetic intensity in FLOP/byte.
- **Energy & Carbon:** CodeCarbon `OfflineEmissionsTracker` (`country_iso_code="POL"`, Warsaw grid), normalized per 10,000-image pass and per 1,000 inferences.
- **Cold-start:** Measured separately in 5 fresh subprocesses (import time, model/session load time, first inference call vs. warm calls 2–25).

## 3. Measurement Controls & Reproducibility
- **Seed:** `42` (PyTorch + NumPy + deterministic input selection).
- **Warm-up:** `10` unmeasured iterations before each timed loop.
- **Repetitions:** `100` timed iterations per configuration (primary protocol).
- **Power & environment:** AC charger plugged in (verified via `pmset -g batt`), heavy background apps closed, `model.eval()` inside `torch.inference_mode()`.
- **Fairness (PyTorch vs. ONNX Runtime):** Both forced to CPU (`CPUExecutionProvider`), matched `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, numerical parity checked (`max |PT - ORT| < 1e-4`), **10 interleaved rounds** alternating `PT -> ORT` and `ORT -> PT` to cancel drift/throttling.

## 4. System Under Test (Pre-Measurement)
- **Machine / CPU:** Apple M1 Pro — 8 physical / 8 logical cores (6 Firestorm P-cores, 2 Icestorm E-cores), 16.0 GB unified LPDDR5 RAM.
- **OS:** macOS 27.0.1 (Build 26A434).
- **Software environment:** conda `mlsys` (Python 3.11.8, PyTorch 2.14.1, torchvision 0.29.1, ONNX Runtime 1.32.0, ONNX 1.23.2, NumPy 2.4.6, pandas 2.2.2, Matplotlib 3.8.4, CodeCarbon 3.3.3).
- **Published Peak References (Apple M1 Pro 8-core):**
  - Memory bandwidth: **200 GB/s** (Apple published M1 Pro spec).
  - CPU NEON FP32 peak (6 P-cores): **614.4 GFLOP/s** (6 × 102.4 GFLOP/s per Firestorm core at ~3.2 GHz; excludes 2 E-cores). Ridge point = **3.07 FLOP/byte**.
  - AMX reference via Apple Accelerate: **~1,360 GFLOP/s** FP32 (M1-family measured AMX peak in published HPC literature). Ridge point = **6.80 FLOP/byte**.

## 5. Statistical Honesty & Known Limitations
- Single averages are never reported without percentiles/spread.
- Runtime difference is compared against **both** within-run spread (IQR, std) and between-round paired bootstrap 95% CI (10,000 resamples) plus Cliff's delta.
- CodeCarbon on Apple Silicon macOS with `psutil` installed uses modeled `cpu_load` (not hardware RAPL counters or `powermetrics`), and RAM power uses an ARM DIMM heuristic—all energy/CO2e numbers are **order-of-magnitude estimates**, recorded with exact backend logs.
- No checkpoints in `lab07/` are modified.
