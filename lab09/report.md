# Lab 9 Report — Inference Benchmarking, Roofline & Energy (`[CII5SE039CI]`)

## Goal

Benchmark `FlexCNN` CPU inference on Fashion-MNIST (Apple M1 Pro) across latency, cold start, batch scaling, thread scaling, empirical roofline ceilings, energy/CO2e estimates, and an interleaved PyTorch vs. ONNX Runtime comparison.

## Method

All runs executed on AC power with `seed=42`, `warmup=10`, and repeated timings (`100` reps; `5` fresh subprocesses for cold start; `10` alternating interleaved rounds of `100` reps for Task 7) via `src/benchmark_lab9.py`. Library versions are recorded in `results/versions.txt`; medians, percentiles, paired 95% CIs, and Cliff's δ are reported with no code listings.

## Results

### 1. Environment & Experimental Protocol

All experiments ran on AC power under a single deterministic configuration (`seed=42`, `warmup=10`, `reps=100` unless noted).

| Parameter | Value |
| --- | --- |
| Timestamp (UTC) | `2026-12-29T20:10:06Z` |
| CPU | Apple M1 Pro — 8 physical / 8 logical cores (`6` P-cores, `2` E-cores) |
| Unified Memory | 16 GB LPDDR5-6400 (200 GB/s nominal peak bandwidth) |
| Power State | `Now drawing from 'AC Power'` |
| OS | `macOS-27.0.1-arm64-arm-64bit` |
| Python / Stack | Python `3.11.8`, PyTorch `2.14.1`, ONNX Runtime `1.32.0`, NumPy `2.4.6`, Pandas `2.2.2`, Matplotlib `3.8.4`, CodeCarbon `3.3.3` |
| PyTorch Build / BLAS | `Release`, `BLAS_INFO=accelerate`, `OpenMP 202011`, `LAPACK` enabled (`COMMIT_SHA=5c4886908584029761b579af026dcfb627c84070`) |
| Model (`FlexCNN`) | `c1=32, c2=64, c3=128, hidden=768, dropout=0.3` (`baseline.onnx`: `3,945,386` bytes / `3.76 MiB`) |
| Dataset | Fashion-MNIST (`lab07.common.load_fashion()`): Train `(55000, 1, 28, 28)`, Test `(10000, 1, 28, 28)` |
| Thread Counts Tested | `[1, 2, 4, 8]` |

*Build note:* Although `torch.__config__.show()` prints a `CUDA_FLAGS` string from upstream build configuration, all runs executed strictly on CPU. On macOS arm64, `BLAS_INFO=accelerate` routes large FP32 matmuls through Apple AMX. Full protocol details are logged in `protocol.md`, raw logs in `results/run_log.txt`, and structured outputs in `results/*.csv` and `results/*.png`.

---

### 2. Task 2 — Single-Sample Latency & Cold Start

**Plot:** `results/plot_task2_latency_hist_coldstart.png` | **Data:** `results/latency_b1_summary.csv`, `results/latency_b1_raw.csv`, `results/cold_start.csv`

![plot_task2_latency_hist_coldstart.png](results/plot_task2_latency_hist_coldstart.png)

### 2.1 Single-Sample Latency (PyTorch, B=1, 1 thread, n=100)

| Metric | Value |
| --- | --- |
| Mean ± Std | `0.4006 ± 0.1041 ms` (`CV = 0.2599` / `26.0%`) |
| Min / p25 / **p50** | `0.3101` / `0.3337` / **`0.3664 ms`** |
| p75 / IQR | `0.4235` / `0.0898 ms` |
| **p95** / **p99** / Max | **`0.5781`** (`1.58× p50`) / **`0.7318`** (`2.00× p50`) / `0.9555 ms` (`2.61× p50`) |
| Throughput (`1 / p50`) | `2,729.0 samples/s` |

The distribution is noticeably right-skewed (`mean > p50`, `CV = 26.0%`), reflecting OS scheduler jitter, P/E core placement, and frequency transitions on unpinned single-thread CPU calls. Later in Task 7 (`n=1,000` interleaved), PyTorch B=1 stabilized to `p50 = 0.3390 ms` (`CV = 11.8%`) under warmer clocks and larger sample count.

### 2.2 Cold Start (Median Across 5 Fresh Subprocesses)

| Runtime | `import_ms` | `load_ms` | `first_call_ms` | `second_call_ms` | `warm_p50_ms` | `cold_to_warm_ratio` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | `0.0010` | `5.4393` | `0.5421` | `0.3305` | `0.3045` | `1.7657` |
| PyTorch | `0.0458` | `6.2714` | `0.6770` | `0.3451` | `0.3095` | `2.1819` |

* **First-call penalty:** Calling the model once warms caches, lazy memory buffers, and kernel dispatch tables—latency drops from `0.5421 ms` → `0.3305 ms` (`+8.5%` vs warm) for ORT and `0.6770 ms` → `0.3451 ms` (`+11.5%` vs warm) for PyTorch on the very second inference.
* **Methodological caveat on `import_ms`:** Sub-millisecond import times (`0.0010 ms` / `0.0458 ms`) indicate the libraries were already cached in `sys.modules` inside the timed window rather than measured from a bare interpreter without prior import. Model load (`5.44–6.27 ms`) and first call dominate the recorded startup overhead. Note also that `cold_to_warm_ratio` reports the median of per-process ratios (`1.7657` vs `0.5421/0.3045 = 1.780` for ORT; `2.1819` vs `0.6770/0.3095 = 2.187` for PyTorch).

---

### 3. Task 3 — Batch Scaling (1 thread)

**Plot:** `results/plot_task3_batch_throughput.png` | **Data:** `results/batch_scaling.csv`

![plot_task3_batch_throughput.png](results/plot_task3_batch_throughput.png)

| Batch | PT p50 (ms) | PT p95 (ms) | PT sps | PT ms/sample | ORT p50 (ms) | ORT p95 (ms) | ORT sps | ORT ms/sample | ORT/PT Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.3071` | `0.3318` | `3,256.7` | `0.3071` | `0.3051` | `0.3588` | `3,277.3` | `0.3051` | `1.006×` |
| 2 | `0.9342` | `1.1727` | `2,140.9` | `0.4671` | `0.5494` | `0.6476` | `3,640.5` | `0.2747` | `1.700×` |
| 4 | `1.4579` | `1.6968` | `2,743.7` | `0.3645` | `1.0212` | `1.0577` | `3,917.0` | `0.2553` | `1.428×` |
| 8 | `2.5396` | `2.5959` | `3,150.1` | `0.3175` | `2.0351` | `2.0511` | **`3,930.9`** | **`0.2544`** | `1.248×` |
| 16 | `6.8195` | `7.1684` | `2,346.2` | `0.4262` | `4.1382` | `4.6288` | `3,866.4` | `0.2586` | `1.648×` |
| 32 | `11.6853` | `12.6413` | `2,738.5` | `0.3652` | `8.3306` | `8.8581` | `3,841.3` | `0.2603` | `1.403×` |
| 64 | `23.5483` | `24.8487` | `2,717.8` | `0.3679` | `16.2970` | `17.0901` | `3,927.1` | `0.2546` | `1.445×` |
| 128 | `45.5167` | `47.8539` | `2,812.2` | `0.3556` | `33.1391` | `33.9888` | `3,862.5` | `0.2589` | `1.373×` |

* **Key findings:** At `B=1`, both runtimes tie (`~3,260 sps`). Beyond `B=1`, ORT's ahead-of-time graph fusion and static memory arena maintain a steady **`3,841–3,931 sps`** plateau (`1.20×` over `B=1`), peaking at `B=8` (`3,930.9 sps`). Single-thread PyTorch never exceeds its `B=1` throughput and exhibits sharp **non-monotonic dips at `B=2` (`-34.3%`) and `B=16` (`-28.0%`)**, consistent with kernel dispatch/workspace-allocation thresholds or transient background contention during the un-interleaved sweep.

---

### 4. Task 4 — Thread Scaling (6P + 2E Cores)

**Plot:** `results/plot_task4_thread_scaling.png` | **Data:** `results/thread_scaling.csv`

![plot_task4_thread_scaling.png](results/plot_task4_thread_scaling.png)

| Runtime | Batch | Threads | p50 (ms) | Throughput (sps) | Speedup vs 1t | Parallel Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 1 | 1 | `0.3085` | `3,241.7` | `1.0000×` | `100.0%` |
| PyTorch | 1 | 2 | `0.4092` | `2,443.9` | `0.7539×` | `37.7%` |
| PyTorch | 1 | 4 | `0.3816` | `2,620.8` | `0.8085×` | `20.2%` |
| PyTorch | 1 | 8 | `0.4696` | `2,129.5` | `0.6569×` | `8.2%` |
| ONNX Runtime | 1 | 1 | `0.3038` | `3,291.3` | `1.0000×` | `100.0%` |
| ONNX Runtime | 1 | 2 | `0.2031` | `4,924.6` | `1.4963×` | `74.8%` |
| ONNX Runtime | 1 | **4** | **`0.1468`** | **`6,810.4`** | **`2.0692×`** | `51.7%` |
| ONNX Runtime | 1 | 8 | `0.1488` | `6,718.9` | `2.0414×` | `25.5%` |
| PyTorch | 128 | 1 | `44.8005` | `2,857.1` | `1.0000×` | `100.0%` |
| PyTorch | 128 | 2 | `25.3655` | `5,046.2` | `1.7662×` | `88.3%` |
| PyTorch | 128 | 4 | `17.1076` | `7,482.0` | `2.6187×` | `65.5%` |
| PyTorch | 128 | **8** | **`16.5190`** | **`7,748.7`** | **`2.7121×`** | `33.9%` |
| ONNX Runtime | 128 | 1 | `33.0160` | `3,876.9` | `1.0000×` | `100.0%` |
| ONNX Runtime | 128 | 2 | `20.1142` | `6,363.7` | `1.6414×` | `82.1%` |
| ONNX Runtime | 128 | **4** | **`12.7825`** | **`10,013.7`** | **`2.5829×`** | `64.6%` |
| ONNX Runtime | 128 | 8 | `13.1281` | `9,750.1` | `2.5149×` | `31.4%` |

* **B=1 contrast:** PyTorch **regresses** with every extra thread (`0.66×` at `8t`) because OpenMP barrier/synchronization cost outweighs `~0.31 ms` of compute. ORT scales cleanly to **`4t` (`2.07×`, `0.1468 ms`)**, then plateaus.
* **B=128 saturation:** Both runtimes hit their practical knee at **`4 threads`** (`~65%` parallel efficiency). Moving from `4t → 8t` gives only `+3.6%` for PyTorch and **`-2.6%` regression for ORT**, likely due to synchronization overhead and stragglers when spilling onto the 2 slower E-cores. Note: `6 threads` (matching the P-core count) was not in `[1, 2, 4, 8]` and is the logical next point to test.

---

### 5. Task 5 — Empirical Roofline Analysis (FP32, 8 threads)

**Plot:** `results/plot_task5_roofline.png` | **Data:** `results/roofline.csv`

![plot_task5_roofline.png](results/plot_task5_roofline.png)

| Workload | Median (ms) | AI (FLOP/byte) | Achieved GFLOP/s | Achieved GB/s | vs NEON-6P Ref | vs AMX Ref |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Matmul `128×128` (FP32, 8t) | `0.0050` | `21.3333` | `834.34` | `39.11` | Compute-bound | Compute-bound |
| Matmul `256×256` (FP32, 8t) | `0.0283` | `42.6667` | `1,187.42` | `27.83` | Compute-bound | Compute-bound |
| **Matmul `512×512` (FP32, 8t)** | `0.1373` | `85.3333` | **`1,954.62`** | `22.91` | Compute-bound | Compute-bound |
| Matmul `1024×1024` (FP32, 8t) | `1.2168` | `170.6667` | `1,764.81` | `10.34` | Compute-bound | Compute-bound |
| Matmul `2048×2048` (FP32, 8t) | `9.8927` | `341.3333` | `1,736.62` | `5.09` | Compute-bound | Compute-bound |
| **Elem-add `16M` (DRAM, 192 MB)** | `1.4823` | `0.0833` | `10.79` | **`129.53`** | Memory-bound | Memory-bound |
| Elem-add `1M` (Cache-scale, 12 MB) | `0.0893` | `0.0833` | `11.20` | `134.42` | Memory-bound | Memory-bound |
| FlexCNN `B=1` (8t, LB bytes) | `0.4882` | `4.0011` | `34.18` | `8.54` | Compute-bound | Memory-bound |
| FlexCNN `B=128` (8t, LB bytes) | `30.7573` | `64.6826` | `69.45` | `1.07` | Compute-bound | Compute-bound |

* **Empirical ceilings & ridge point:** Peak matmul (`1,954.62 GFLOP/s`) occurs at `512×512` (~3 MB working set, L2-resident) before easing to `1,736.62 GFLOP/s` at `2048×2048` (~48 MB, DRAM/SLC-spilling). Streaming `Elem-add 16M` achieves **`129.53 GB/s`** (`64.8%` of Apple's nominal 200 GB/s unified memory peak), placing the empirical AMX ridge point at **`1,954.62 / 129.53 ≈ 15.09 FLOP/byte`**.
* **FlexCNN bottleneck:** At `~16.69 MFLOPs/sample`, `B=1` (`AI=4.00`) is **memory-bound vs AMX** and **compute-bound vs NEON-6P**, while `B=128` (`AI=64.68`) is **compute-bound vs both**. However, `FlexCNN` achieves only **`1.75%` (`B=1`)** and **`3.55%` (`B=128`)** of the matmul ceiling (and `6.60%` / `0.83%` of DRAM bandwidth). The massive headroom gap stems from non-fused conv/pooling/ReLU stages, lower-bound traffic accounting (ignoring im2col and intermediate activation reloads), dispatch overhead, and 8-thread contention.
* **Cross-task discrepancy:** `FlexCNN B=128, 8t` took `30.76 ms` here vs `16.52 ms` in Task 4 (`1.86×` difference), pointing to measurement/scheduling variance or differing runtime state across PyTorch 8-thread runs (worth re-timing inside the same pinned harness).

---

### 6. Task 6 — Energy & Carbon Footprint (`CodeCarbon 3.3.3`)

**Data:** `results/codecarbon_summary.csv`, `results/codecarbon_emissions.csv`

| Run | Samples | Passes | Duration (s) | CPU Power (W) | RAM Power (W) | CPU kWh | RAM kWh | Total kWh | Total gCO₂e | Wh / 1k samples | gCO₂e / 1k samples | Wh / 10k pass | gCO₂e / 10k pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_1epoch` | `55,000` | 1 | `38.99` | `9.74` | `3.0` | `0.000106` | `0.000032` | `0.000138` | `0.081177` | `0.002508` | `0.001476` | `0.025076` | `0.014759` |
| `inference_5x10k_window` | `50,000` | 5 | `12.61` (`2.41 s`/pass) | `11.31` | `3.0` | `0.000041` | `0.000010` | `0.000051` | `0.030027` | `0.001020` | `0.000601` | `0.010203` | `0.006005` |

* **Relative cost & break-even:** On a per-sample basis, 1 training epoch (`1,410.7 samples/s`) uses **`2.46×`** more energy and CO₂e than inference (`~4,143 samples/s` single 10k pass). Comparing 1 full training epoch (`55k` samples, `0.000138 kWh`) against one `10k`-sample test pass (`~0.0000102 kWh`), **break-even is ~13.5 inference passes (`~135k` samples)**.
* **Implied grid intensity:** CodeCarbon applied **`~588.5 gCO₂e/kWh`** (`0.081177 g / 0.000138 kWh`). RAM accounts for `23.2%` of training energy and `19.6%` of inference energy under the fixed `3.0 W` model.
* **Critical backend limitations:**
  1. **Software estimation fallback (`cpu_load`):** macOS blocks `powermetrics` without `sudo`, and `lscpu` is missing (`Errno 2`, defaulting physical CPUs to `1`). CodeCarbon therefore fell back to its `cpu_load` model with an `8.5 W` idle floor (`10%` of the `85 W` TDP constant in machine mode). Integrated GPU energy was untracked.
  2. **Transient power spike:** During inference at `2026-12-29 21:12:05.909`, CodeCarbon logged a single **`33.85 W`** sample (`Δ = 0.000009 kWh` vs `~9.5–10.4 W` on every prior second), inflating mean inference CPU power (`11.31 W`) *above* training (`9.74 W`). Values are therefore valid as rough relative estimates on this machine, not certified hardware power measurements.

---

### 7. Task 7 — Rigorous Interleaved Comparison (PyTorch vs. ONNX Runtime)

**Plot:** `results/plot_task7_pt_vs_ort.png` | **Data:** `results/comparison_interleaved.csv`

![plot_task7_pt_vs_ort.png](results/plot_task7_pt_vs_ort.png)

* **Protocol:** 1 thread, `seed=42`, `warmup=10`, **10 alternating interleaved rounds** (`PT→ORT`, `ORT→PT`, …) × `100` reps/round (`n = 1,000` pooled samples per runtime per batch).
* **Numerical parity check:** `max_abs_diff_2k = 2.34e-05`, `max_abs_diff_b1 = 6.68e-06` — **PASSED** (`< 1e-4` FP32 tolerance).

| Metric | B=1 PyTorch | B=1 ONNX Runtime | B=128 PyTorch | B=128 ONNX Runtime |
| --- | ---: | ---: | ---: | ---: |
| Mean ± Std (ms) | `0.3401 ± 0.0401` | `0.3090 ± 0.0073` | `45.54 ± 0.806` | `33.01 ± 0.172` |
| **p50 (ms)** | `0.3390` | **`0.3084`** | `45.97` | **`33.03`** |
| p25 / p75 / IQR (ms) | `0.3180` / `0.3475` / `0.0295` | `0.3041` / `0.3122` / `0.0080` | `44.69` / `46.13` / `1.436` | `33.01` / `33.06` / `0.045` |
| p95 / p99 / Max (ms) | `0.3898` / `0.4490` / `1.0198` | `0.3184` / `0.3258` / `0.4182` | `46.34` / `47.58` / `48.58` | `33.10` / `33.34` / `35.13` |
| **CV (%)** | `11.80%` | **`2.35%`** (`5.0×` lower) | `1.77%` | **`0.52%`** (`3.4×` lower) |
| Median Diff `PT − ORT` [95% CI] | `+0.0345 ms` `[0.0079, 0.0368]` | — | `+12.89 ms` `[11.66, 13.07]` | — |
| Median Speedup `PT / ORT` [95% CI] | **`1.111×`** `[1.026×, 1.119×]` | — | **`1.390×`** `[1.353×, 1.396×]` | — |
| Round-diff Std / Max IQR / Pooled Std (ms) | `0.0191` / `0.0295` / `0.0288` | — | `0.692` / `1.436` / `0.582` | — |
| **Cliff's δ** / Exceeds Noise? | **`0.767`** (large) / Yes (CI≠0, >IQR, >Std) | — | **`1.000`** (complete separation) / Yes | — |

ONNX Runtime beats PyTorch decisively at both batch sizes: lower median latency (`1.11×` at `B=1`, `1.39×` at `B=128`), much tighter tail latency (`p99` cut by **`27.4%`** at `B=1` and **`29.9%`** at `B=128`), and `3.4–5.0×` lower variance.

---

## Three Conclusions

1. **ONNX Runtime is consistently faster and tighter than PyTorch on CPU:** Across 10 interleaved rounds (1 thread), ORT outperformed PyTorch by `1.11×` at `B=1` (`0.3084` vs `0.3390 ms`, Cliff's δ=`0.767`) and `1.39×` at `B=128` (`33.03` vs `45.97 ms`, δ=`1.000`), with both 95% CIs excluding zero and `3.4–5.0×` lower variance.
2. **Four threads is the optimal setting on this 6P+2E Apple M1 Pro:** `ORT, B=128, 4t` reached peak throughput at `10,013.7 samples/s` (`12.78 ms`). Scaling to 8 threads yielded minimal gain for PyTorch (`+3.6%`), regressed ORT (`-2.6%`), and slowed PyTorch down at `B=1` (`0.66×` at `8t`).
3. **FlexCNN is under-utilizing hardware, and energy values are estimates:** It achieved only `1.8%–3.6%` of the empirical `1,954.6 GFLOP/s` matmul peak (ridge `15.09 FLOP/byte`, DRAM `129.53 GB/s`), pointing to dispatch and non-fused op overhead. CodeCarbon estimated `2.46×` higher energy per sample for training than inference (~`13.5` 10k-sample passes per epoch), using macOS `cpu_load` fallback instead of `sudo powermetrics`.

## Engineering Recommendations & Next Steps

1. **Production CPU config (Apple M1 Pro):** Ship **ONNX Runtime** with **`4` intra-op threads** (`0.147 ms` / `6,810 sps` for real-time `B=1`; `12.78 ms` / **`10,014 sps`** for batched `B=128`). Avoid `8` threads on `6P+2E` chips and avoid multi-threading PyTorch at `B=1`.
2. **Closing the Roofline gap:** With `FlexCNN` at only `1.8%–3.6%` of the empirical matmul peak, pursue **INT8 / FP16 quantization** (ORT dynamic/static QDQ), **CoreML / MPS execution provider** evaluation for Apple Silicon GPU/ANE, and test `threads=6` to isolate pure P-core scaling.
3. **Measurement hardening:** Re-run Task 6 under `sudo powermetrics` (or external wall-meter logging) to replace CodeCarbon's `cpu_load` fallback, measure `import_ms` in truly fresh Python processes without pre-cached modules, and re-check PyTorch `B=128, 8t` (`16.52 ms` vs `30.76 ms` between Tasks 4 and 5).
