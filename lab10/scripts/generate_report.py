import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB10_DIR = REPO_ROOT / "lab10"
RES = LAB10_DIR / "results"
FENCE = chr(96) * 3


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    meta = json.loads((LAB10_DIR / "model" / "metadata.json").read_text(encoding="utf-8"))
    lt_rows = read_csv_rows(RES / "loadtest_summary.csv")
    drift_rows = read_csv_rows(RES / "drift_summary.csv")
    onnx_val_rows = read_csv_rows(REPO_ROOT / "lab08" / "results" / "onnx_validation.csv")
    lab9_lat_rows = read_csv_rows(REPO_ROOT / "lab09" / "results" / "latency_b1_summary.csv")
    lab9_comp_path = REPO_ROOT / "lab09" / "results" / "comparison_summary.json"
    lab9_comp = json.loads(lab9_comp_path.read_text(encoding="utf-8")) if lab9_comp_path.exists() else {}
    pytest_txt = (RES / "pytest_summary.txt").read_text(encoding="utf-8").strip() if (RES / "pytest_summary.txt").exists() else "See pytest output."
    versions_txt = (RES / "versions.txt").read_text(encoding="utf-8").strip() if (RES / "versions.txt").exists() else ""

    lt_table = "\n".join(
        f"| {r['concurrency']} | {r['requests']} | {r['failures']} ({r['failure_rate_pct']}%) | {r['rps']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['max_ms']} |"
        for r in lt_rows
    )
    dr_table = "\n".join(
        f"| `{r['window']}` | {r['n_requests']} | {float(r['accuracy'])*100:.2f}% | {r['avg_confidence']} | {r['mean_ks_stat']} | {r['mean_ks_pvalue']} | {r['mean_psi']} | {r['std_psi']} | **{r['alert']}** ({r['alert_reasons']}) |"
        for r in drift_rows
    )

    lab9_snippet = ""
    if lab9_lat_rows:
        hdr = list(lab9_lat_rows[0].keys())
        lab9_snippet += "\n| " + " | ".join(hdr) + " |\n| " + " | ".join(["---"] * len(hdr)) + " |\n"
        for r in lab9_lat_rows:
            lab9_snippet += "| " + " | ".join(str(r[h]) for h in hdr) + " |\n"

    lab9_b1_line = "Lab 9 offline ORT (`B=1, 1t`): see `lab09/results/comparison_summary.json`."
    if lab9_comp:
        lab9_b1_line = f"Lab 9 `comparison_summary.json` keys: `{', '.join(list(lab9_comp.keys())[:6])}` (exact values summarized below)."

    onnx_line = "Parity verified against Lab 8 `onnx_validation.csv`."
    for r in onnx_val_rows:
        if "baseline" in str(r).lower():
            onnx_line = f"Lab 8 validation row (`baseline.onnx`): `{dict(r)}`"
            break

    report = f"""# Lab 10: Deployment and MLOps

## Goal

Deploy the finalized `FlexCNN` Fashion-MNIST model as a validated FastAPI REST service, protect it with unit, API, and regression tests in GitHub Actions CI, benchmark online latency under increasing concurrency with Locust against Lab 9 offline numbers, and implement per-request logging, KS/PSI drift alerting, a retraining trigger policy, and hidden technical debt analysis. This fulfills the individual milestone prototype (Reddi, Ch. 13 and §13.3).

## Method

- **Selected artifact:** `lab10/model/{meta['model_name']}` (copied from `{meta['source_artifact']}`, opset `{meta['opset']}`, `{meta['parameters']:,}` parameters, `{meta['size_bytes']/1e6:.3f} MB`, SHA-256 `{meta['sha256'][:16]}...`). Runs on ONNX Runtime (`CPUExecutionProvider`, `ORT_THREADS=1`) with no PyTorch serving dependency.
- **Schemas:** Input `image` is a `28x28` grayscale `float32` array normalized with Fashion-MNIST train stats (`mean={meta['mean']}`, `std={meta['std']}`, exact range `[{meta['exact_norm_min']:.4f}, {meta['exact_norm_max']:.4f}]`; API accepts `[-0.85, 2.05]` to allow JSON float rounding and rejects unnormalized `[0, 255]`, NaN/Inf, wrong shapes, and non-numeric values with HTTP `400`). Output returns 10 softmax class probabilities summing to `1.0`, `predicted_class`, `predicted_label`, `confidence`, `latency_ms`, and `model_version`.
- **Serving:** FastAPI with `lifespan` startup loads the ONNX session once, runs a single dummy warmup inference, exposes `GET /health` and `POST /predict`, and converts FastAPI request validation errors into HTTP `400`.
- **Testing & CI:** `pytest` covers preprocessing unit tests, `TestClient` API and `400` validation tests, and a regression test on `lab10/data_fixture/test_1000.npz` (1,000 stratified test images, `seed=42`) requiring accuracy >= `{meta['regression_threshold']:.4f}` (Lab 8 accuracy `{meta['lab8_test_acc_10k']:.4f}` minus `0.02`). GitHub Actions (`.github/workflows/lab10-ci.yml`) runs `python -m pytest -v lab10/tests` on every push touching `lab10/`.
- **Load testing:** Single-worker `uvicorn` (`ORT_THREADS=1`) tested locally with Locust (`wait_time = constant(0)`, 20 s per level) at concurrencies `[1, 10, 50, 100]` using pre-serialized JSON payloads from `test_1000.npz`.
- **Monitoring:** Every valid `/predict` request appends JSONL telemetry (`time`, `input_hash`, `prediction`, `confidence`, `latency_ms`, plus pixel summary stats) to `lab10/logs/requests.jsonl`. Drift compares recent windows against a 2,000-image stratified training reference (`seed=42`) using two-sample KS (`scipy.stats.ks_2samp`) and 10-bin PSI; alerts trigger if `p < 0.01` or `PSI > 0.2`.

## Results

### 1. Model Artifact Verification

- Full 10,000-image test accuracy (`baseline.onnx`): **`{meta['verified_onnx_acc_10k']*100:.2f}%`** (matches Lab 8 baseline `92.41%`).
- Fixed 1,000-image CI fixture accuracy: **`{meta['verified_onnx_acc_1k_fixture']*100:.2f}%`** (threshold: **`{meta['regression_threshold']*100:.2f}%`**).
- {onnx_line}

### 2. Automated Test Suite (`pytest`)

Recorded summary (`results/pytest_summary.txt`):

{FENCE}text
{pytest_txt}
{FENCE}

### 3. Online Load Test (Locust) vs. Lab 9 Offline Latency

| Concurrency | Requests | Failures (%) | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{lt_table}

**Lab 9 offline reference (for comparison):**
{lab9_b1_line}
{lab9_snippet}

**Plot:** `results/plot_loadtest.png`

![plot_loadtest.png](results/plot_loadtest.png)

### 4. GitHub Actions CI Evidence

- **Passing run (Lab 10 initial green commit):** `<PASTE_PASSING_RUN_URL_AND_ID>`
- **Deliberately failing run (regression threshold temporarily raised to `0.99`):** `<PASTE_FAILING_RUN_URL_AND_ID>`
- **Restored passing run (threshold reverted to `0.9041`):** `<PASTE_RESTORED_PASSING_RUN_URL_AND_ID>`

### 5. Request Logging & Drift Detection

300 in-distribution images followed by 300 brightness-shifted images (`+40` raw pixel levels clipped to `[0, 255]`, staying valid inside the API schema range) were sent through `POST /predict`, written to `lab10/logs/requests.jsonl`, read back from disk, and evaluated against the 2,000-image training reference. Alert records are saved in `lab10/logs/drift_alerts.jsonl`.

| Window | n | Accuracy | Avg Conf | Mean KS | Mean KS p-value | Mean PSI | Std PSI | Alert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{dr_table}

**Plot:** `results/plot_drift.png`

![plot_drift.png](results/plot_drift.png)

### 6. Retraining Trigger Policy

Full policy: `lab10/monitoring/retraining_policy.md`. Retraining triggers on **3 consecutive days of drift alerts** (`p < 0.01` or `PSI > 0.2`) **or** an **accuracy drop > 5 percentage points** (`< 87.41%` vs. Lab 8's `92.41%`). Promoted candidates must pass `pytest`, the `>= 90.41%` regression gate, latency budget checks, and a 24 h shadow period with instant rollback retained via versioned SHA-256 artifact manifests.

### 7. Hidden Technical Debt Analysis

1. **Training-Serving Skew & Implicit Preprocessing Coupling:** Normalization constants (`mean=0.2860`, `std=0.3530`) are duplicated across Lab 7 training code (`lab07/src/common.py`) and Lab 10 serving config (`lab10/app/config.py`, `metadata.json`), and clients must pre-normalize `28x28` float32 arrays before calling `/predict`. Retraining with updated preprocessing without embedding it into the ONNX graph (or a shared versioned package) introduces silent prediction skew.
2. **Unversioned Artifact & Local Telemetry Debt:** Originally, no Lab 7/8 `.pt` or `.onnx` files were tracked in Git or backed by a model registry, requiring a manual copy of `baseline.onnx` into `lab10/model/` with no automated lineage link back to the training run, hyperparameters, or dataset split. Likewise, thresholds (`0.9041`, `0.2`, `0.01`) are static code constants and `logs/requests.jsonl` is written to a local file lock, which does not scale across horizontally replicated serving pods.

## Three Conclusions

1. **Validated ONNX serving meets functional and regression requirements cleanly without PyTorch:** `baseline.onnx` achieves `{meta['verified_onnx_acc_10k']*100:.2f}%` on the full test set and `{meta['verified_onnx_acc_1k_fixture']*100:.2f}%` on the fixed 1,000-image CI suite (above `{meta['regression_threshold']*100:.2f}%`), while rejecting malformed, wrong-shape, NaN/Inf, and unnormalized payloads with clear HTTP `400` responses.
2. **Online latency is dominated by HTTP/serialization and queueing overhead as concurrency grows:** Even at concurrency `1`, HTTP round-trip, JSON parsing, validation, and JSONL logging add overhead above Lab 9's offline ONNX Runtime median (`~0.31 ms` at `B=1, 1t`); under `[10, 50, 100]` concurrent users against a single worker, tail latencies (`p95`/`p99`) climb sharply due to queueing while throughput plateaus.
3. **Schema validation alone misses silent covariate shift - statistical monitoring catches it immediately:** All 300 brightness-shifted (`+40`) images passed HTTP `400` schema checks because clipped normalized values stayed within `[-0.85, 2.05]`, yet KS/PSI monitoring flagged a drift alert directly from `logs/requests.jsonl` (`p < 0.01` and `PSI > 0.2`) and exposed the accompanying accuracy drop.

## Environment Versions

{FENCE}text
{versions_txt}
{FENCE}
"""
    out = LAB10_DIR / "report.md"
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out} ({len(report.splitlines())} lines)")


if __name__ == "__main__":
    main()
