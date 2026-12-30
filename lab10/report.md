# Lab 10: Deployment and MLOps

## Goal

Deploy the finalized `FlexCNN` Fashion-MNIST model as a validated FastAPI REST service, protect it with unit, API, and regression tests in GitHub Actions CI, benchmark online latency under increasing concurrency with Locust against Lab 9 offline numbers, and implement per-request logging, KS/PSI drift alerting, a retraining trigger policy, and hidden technical debt analysis. This fulfills the individual milestone prototype (Reddi, Ch. 13 and §13.3).

## Method

- **Selected artifact:** `lab10/model/baseline.onnx` (copied from `lab08/results/onnx/baseline.onnx`, opset `17`, `985,866` parameters, `3.945 MB`, SHA-256 `049b2bd581dd39ef...`). Runs on ONNX Runtime (`CPUExecutionProvider`, `ORT_THREADS=1`) with no PyTorch serving dependency.
- **Schemas:** Input `image` is a `28x28` grayscale `float32` array normalized with Fashion-MNIST train stats (`mean=0.286`, `std=0.353`, exact range `[-0.8102, 2.0227]`; API accepts `[-0.85, 2.05]` to allow JSON float rounding and rejects unnormalized `[0, 255]`, NaN/Inf, wrong shapes, and non-numeric values with HTTP `400`). Output returns 10 softmax class probabilities summing to `1.0`, `predicted_class`, `predicted_label`, `confidence`, `latency_ms`, and `model_version`.
- **Serving:** FastAPI with `lifespan` startup loads the ONNX session once, runs a single dummy warmup inference, exposes `GET /health` and `POST /predict`, and converts FastAPI request validation errors into HTTP `400`.
- **Testing & CI:** `pytest` covers preprocessing unit tests, `TestClient` API and `400` validation tests, and a regression test on `lab10/data_fixture/test_1000.npz` (1,000 stratified test images, `seed=42`) requiring accuracy >= `0.9041` (Lab 8 accuracy `0.9241` minus `0.02`). GitHub Actions (`.github/workflows/lab10-ci.yml`) runs `python -m pytest -v lab10/tests` on every push touching `lab10/`.
- **Load testing:** Single-worker `uvicorn` (`ORT_THREADS=1`) tested locally with Locust (`wait_time = constant(0)`, 20 s per level) at concurrencies `[1, 10, 50, 100]` using pre-serialized JSON payloads from `test_1000.npz`.
- **Monitoring:** Every valid `/predict` request appends JSONL telemetry (`time`, `input_hash`, `prediction`, `confidence`, `latency_ms`, plus pixel summary stats) to `lab10/logs/requests.jsonl`. Drift compares recent windows against a 2,000-image stratified training reference (`seed=42`) using two-sample KS (`scipy.stats.ks_2samp`) and 10-bin PSI; alerts trigger if `p < 0.01` or `PSI > 0.2`.

## Results

### 1. Model Artifact Verification

- Full 10,000-image test accuracy (`baseline.onnx`): **`92.41%`** (matches Lab 8 baseline `92.41%`).
- Fixed 1,000-image CI fixture accuracy: **`92.10%`** (threshold: **`90.41%`**).
- Lab 8 validation row (`baseline.onnx`): `{'model': 'baseline', 'exporter': 'TorchScript-based exporter (dynamo=False), opset 17', 'onnx_size_bytes': '3945386', 'max_abs_logit_diff': '2.34e-05', 'batch1_diff': '6.68e-06', 'argmax_agreement': '1.0', 'ort_test_acc': '0.9241', 'ort_latency_b1_ms': '0.3054', 'ort_latency_b128_ms': '32.544', 'torch_latency_b1_ms': '0.3019', 'torch_latency_b128_ms': '29.779', 'onnxruntime_version': '1.32.0', 'onnx_version': '1.23.2'}`

### 2. Automated Test Suite (`pytest`)

Recorded summary (`results/pytest_summary.txt`):

```text
============================= test session starts ==============================
platform darwin -- Python 3.11.8, pytest-9.2.0, pluggy-1.7.0 -- /opt/anaconda3/envs/mlsys/bin/python
cachedir: .pytest_cache
rootdir: /Users/hopemiyagi/ml-systems-labs
plugins: locust-2.49.0, anyio-4.16.0
collecting ... collected 18 items

lab10/tests/test_api.py::test_health_and_single_load PASSED              [  5%]
lab10/tests/test_api.py::test_predict_schema_and_logging PASSED          [ 11%]
lab10/tests/test_api.py::test_predict_bad_inputs_return_400 PASSED       [ 16%]
lab10/tests/test_preprocessing.py::test_normalize_uint8_bounds_and_shape PASSED [ 22%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_valid PASSED [ 27%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[not-a-list-nested list] PASSED [ 33%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img1-28 rows] PASSED [ 38%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img2-28 values] PASSED [ 44%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img3-row 5] PASSED [ 50%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img4-NaN or Inf] PASSED [ 55%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img5-NaN or Inf] PASSED [ 61%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img6-out of normalized range] PASSED [ 66%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img7-out of normalized range] PASSED [ 72%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img8-finite number] PASSED [ 77%]
lab10/tests/test_preprocessing.py::test_validate_normalized_image_rejects_bad_inputs[bad_img9-finite number] PASSED [ 83%]
lab10/tests/test_preprocessing.py::test_softmax_stability_and_sum PASSED [ 88%]
lab10/tests/test_preprocessing.py::test_input_sha256_deterministic_and_sensitive PASSED [ 94%]
lab10/tests/test_regression.py::test_regression_accuracy_fixed_1000 PASSED [100%]

=============================== warnings summary ===============================
../../../opt/anaconda3/envs/mlsys/lib/python3.11/site-packages/fastapi/testclient.py:1
  /opt/anaconda3/envs/mlsys/lib/python3.11/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 18 passed, 1 warning in 1.02s =========================
```

### 3. Online Load Test (Locust) vs. Lab 9 Offline Latency

| Concurrency | Requests | Failures (%) | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14032 | 0 (0.0%) | 701.61 | 1.0 | 2.0 | 2.0 | 9.783 |
| 10 | 24534 | 0 (0.0%) | 1225.68 | 8.0 | 11.0 | 12.0 | 25.071 |
| 50 | 23184 | 0 (0.0%) | 1157.97 | 42.0 | 50.0 | 59.0 | 121.999 |
| 100 | 23041 | 0 (0.0%) | 1150.84 | 86.0 | 95.0 | 100.0 | 147.254 |

**Lab 9 offline reference (for comparison):**
Lab 9 offline `B=1, 1t` pooled (`n=1,000`, `10` rounds × `100` reps): ORT `p50=0.3084 ms`, `p95=0.3184 ms`, `p99=0.3258 ms`, `mean=0.3090 ms`; PyTorch `p50=0.3390 ms`, `p95=0.3898 ms`, `p99=0.4490 ms`, `mean=0.3401 ms` (median speedup `1.11×` ORT over PyTorch). At `B=128`: ORT `p50=33.0346 ms` vs. PyTorch `p50=45.9712 ms` (`1.39×`).

| n | mean_ms | std_ms | min_ms | p25_ms | p50_ms | p75_ms | iqr_ms | p95_ms | p99_ms | max_ms | cv | throughput_sps | threads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 0.40062785 | 0.10412393700277121 | 0.310125 | 0.3337085 | 0.36643749999999997 | 0.42348975 | 0.08978124999999998 | 0.5780833499999998 | 0.7318020000000012 | 0.955542 | 0.25990189399656366 | 2728.9783387344364 | 1 |


**Plot:** `results/plot_loadtest.png`

![plot_loadtest.png](results/plot_loadtest.png)

### 4. GitHub Actions CI Evidence

- **Passing run (Lab 10 initial green commit):** `Run `52641404326` — https://github.com/vistula-team-project-72995/ml-systems-labs/actions/runs/52641404326`
- **Deliberately failing run (regression threshold temporarily raised to `0.99`):** `Run `52641801392` — https://github.com/vistula-team-project-72995/ml-systems-labs/actions/runs/52641801392`
- **Restored passing run (threshold reverted to `0.9041`):** `Run `52641884515` — https://github.com/vistula-team-project-72995/ml-systems-labs/actions/runs/52641884515`

### 5. Request Logging & Drift Detection

300 in-distribution images followed by 300 brightness-shifted images (`+40` raw pixel levels clipped to `[0, 255]`, staying valid inside the API schema range) were sent through `POST /predict`, written to `lab10/logs/requests.jsonl`, read back from disk, and evaluated against the 2,000-image training reference. Alert records are saved in `lab10/logs/drift_alerts.jsonl`.

| Window | n | Accuracy | Avg Conf | Mean KS | Mean KS p-value | Mean PSI | Std PSI | Alert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `normal_test` | 300 | 93.33% | 0.9389 | 0.068 | 1.712e-01 | 0.0297 | 0.0289 | **False** (none) |
| `shifted_brightness_plus40` | 300 | 81.33% | 0.7846 | 0.4927 | 1.666e-58 | 4.1731 | 1.2369 | **True** (KS p=1.666e-58 < 0.01; PSI=4.1731 > 0.2; KS p=2.395e-05 < 0.01; PSI=1.2369 > 0.2) |

**Plot:** `results/plot_drift.png`

![plot_drift.png](results/plot_drift.png)

### 6. Retraining Trigger Policy

Full policy: `lab10/monitoring/retraining_policy.md`. Retraining triggers on **3 consecutive days of drift alerts** (`p < 0.01` or `PSI > 0.2`) **or** an **accuracy drop > 5 percentage points** (`< 87.41%` vs. Lab 8's `92.41%`). Promoted candidates must pass `pytest`, the `>= 90.41%` regression gate, latency budget checks, and a 24 h shadow period with instant rollback retained via versioned SHA-256 artifact manifests.

### 7. Hidden Technical Debt Analysis

1. **Training-Serving Skew & Implicit Preprocessing Coupling:** Normalization constants (`mean=0.2860`, `std=0.3530`) are duplicated across Lab 7 training code (`lab07/src/common.py`) and Lab 10 serving config (`lab10/app/config.py`, `metadata.json`), and clients must pre-normalize `28x28` float32 arrays before calling `/predict`. Retraining with updated preprocessing without embedding it into the ONNX graph (or a shared versioned package) introduces silent prediction skew.
2. **Unversioned Artifact & Local Telemetry Debt:** Originally, no Lab 7/8 `.pt` or `.onnx` files were tracked in Git or backed by a model registry, requiring a manual copy of `baseline.onnx` into `lab10/model/` with no automated lineage link back to the training run, hyperparameters, or dataset split. Likewise, thresholds (`0.9041`, `0.2`, `0.01`) are static code constants and `logs/requests.jsonl` is written to a local file lock, which does not scale across horizontally replicated serving pods.

## Three Conclusions

1. **Validated ONNX serving meets functional and regression requirements cleanly without PyTorch:** `baseline.onnx` achieves `92.41%` on the full test set and `92.10%` on the fixed 1,000-image CI suite (above `90.41%`), while rejecting malformed, wrong-shape, NaN/Inf, and unnormalized payloads with clear HTTP `400` responses.
2. **Online latency is dominated by HTTP/serialization and queueing overhead as concurrency grows:** Even at concurrency `1`, HTTP round-trip, JSON parsing, validation, and JSONL logging add overhead above Lab 9's offline ONNX Runtime median (`~0.31 ms` at `B=1, 1t`); under `[10, 50, 100]` concurrent users against a single worker, tail latencies (`p95`/`p99`) climb sharply due to queueing while throughput plateaus.
3. **Schema validation alone misses silent covariate shift - statistical monitoring catches it immediately:** All 300 brightness-shifted (`+40`) images passed HTTP `400` schema checks because clipped normalized values stayed within `[-0.85, 2.05]`, yet KS/PSI monitoring flagged a drift alert directly from `logs/requests.jsonl` (`p < 0.01` and `PSI > 0.2`) and exposed the accompanying accuracy drop.

## Environment Versions

```text
python==3.11.8 (macOS-27.0.1-arm64-arm-64bit)
fastapi==0.165.0
uvicorn==0.55.0
pydantic==2.14.4
pytest==9.2.0
httpx==0.29.0
locust==2.49.0
scipy==1.17.1
numpy==2.4.6
pandas==2.2.2
torch==2.14.1
torchvision==0.29.1
onnx==1.23.2
onnxruntime==1.32.0
```
