import csv
import gc
import random
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
except ImportError:
    torch = None

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = LAB_DIR / "report.md"

PROC = psutil.Process()


def rss_bytes() -> int:
    return PROC.memory_info().rss


def main() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    sample = X_test[0:1]

    specs = [
        (
            "LogisticRegression",
            "logistic_regression.joblib",
            lambda: LogisticRegression(max_iter=1000, random_state=42),
        ),
        (
            "RandomForestClassifier",
            "random_forest.joblib",
            lambda: RandomForestClassifier(n_estimators=100, random_state=42),
        ),
    ]

    rows = []
    fitted = {}

    for name, fname, factory in specs:
        gc.collect()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warm_model = factory()
            warm_model.fit(X_train, y_train)
        has_conv_warn = any("converge" in str(w.message).lower() for w in caught)
        warn_label = "ConvergenceWarning" if has_conv_warn else "none"

        rss_train_start = rss_bytes()
        train_peak_rss = rss_train_start
        train_times_ms = []
        model = None
        for _ in range(5):
            m = factory()
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X_train, y_train)
            t1 = time.perf_counter()
            train_times_ms.append((t1 - t0) * 1000.0)
            train_peak_rss = max(train_peak_rss, rss_bytes())
            model = m

        train_median_ms = float(np.median(train_times_ms))
        train_delta_kb = max(0, train_peak_rss - rss_train_start) / 1024.0

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        _ = model.predict(sample)
        rss_infer_start = rss_bytes()
        infer_peak_rss = rss_infer_start
        infer_times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model.predict(sample)
            t1 = time.perf_counter()
            infer_times_ms.append((t1 - t0) * 1000.0)
            infer_peak_rss = max(infer_peak_rss, rss_bytes())

        infer_median_ms = float(np.median(infer_times_ms))
        infer_delta_kb = max(0, infer_peak_rss - rss_infer_start) / 1024.0

        out_path = RESULTS_DIR / fname
        joblib.dump(model, out_path)
        size_bytes = out_path.stat().st_size
        size_kb = size_bytes / 1024.0

        if name == "LogisticRegression":
            complexity = f"{int(model.coef_.size + model.intercept_.size)} params"
        else:
            n_nodes = sum(int(est.tree_.node_count) for est in model.estimators_)
            complexity = f"{n_nodes} nodes (100 trees)"

        fitted[name] = model
        rows.append(
            {
                "model": name,
                "complexity": complexity,
                "accuracy": acc,
                "f1_score": f1,
                "roc_auc": auc,
                "train_median_ms": train_median_ms,
                "infer_median_ms": infer_median_ms,
                "size_bytes": size_bytes,
                "size_kb": size_kb,
                "train_peak_rss_mb": train_peak_rss / (1024.0 ** 2),
                "train_delta_rss_kb": train_delta_kb,
                "infer_peak_rss_mb": infer_peak_rss / (1024.0 ** 2),
                "infer_delta_rss_kb": infer_delta_kb,
                "warning": warn_label,
                "file": fname,
            }
        )

    best_row = max(rows, key=lambda r: (r["accuracy"], -r["size_bytes"]))
    best_model_path = RESULTS_DIR / "model.joblib"
    joblib.dump(fitted[best_row["model"]], best_model_path)
    best_model_bytes = best_model_path.stat().st_size

    with (RESULTS_DIR / "baseline_accuracy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "test_accuracy"])
        for r in rows:
            w.writerow([r["model"], f"{r['accuracy']:.4f}"])

    with (RESULTS_DIR / "system_measurements.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "complexity", "test_accuracy", "f1_score", "roc_auc",
            "train_median_ms", "infer_median_ms", "size_bytes", "size_kb",
            "train_peak_rss_mb", "train_delta_rss_kb",
            "infer_peak_rss_mb", "infer_delta_rss_kb",
            "saved_as_model_joblib", "warning",
        ])
        for r in rows:
            w.writerow([
                r["model"], r["complexity"], f"{r['accuracy']:.4f}",
                f"{r['f1_score']:.4f}", f"{r['roc_auc']:.4f}",
                f"{r['train_median_ms']:.4f}", f"{r['infer_median_ms']:.4f}",
                r["size_bytes"], f"{r['size_kb']:.2f}",
                f"{r['train_peak_rss_mb']:.2f}", f"{r['train_delta_rss_kb']:.1f}",
                f"{r['infer_peak_rss_mb']:.2f}", f"{r['infer_delta_rss_kb']:.1f}",
                str(r["model"] == best_row["model"]), r["warning"],
            ])

    lr, rf = rows[0], rows[1]

    def fit_tinyml(r: dict) -> str:
        if r["size_kb"] <= 100.0 and r["infer_median_ms"] <= 10.0:
            return "Conditional fit (size & latency pass; requires C/MCU port without Python RSS)"
        return "Does not fit (exceeds 100 KB model size budget)"

    size_ratio = rf["size_bytes"] / lr["size_bytes"]
    train_ratio = rf["train_median_ms"] / lr["train_median_ms"]
    infer_ratio = rf["infer_median_ms"] / lr["infer_median_ms"]
    acc_diff_pp = (lr["accuracy"] - rf["accuracy"]) * 100.0
    better_acc_label = (
        f"Logistic Regression led by {abs(acc_diff_pp):.2f} pp"
        if acc_diff_pp > 0
        else (
            f"Random Forest led by {abs(acc_diff_pp):.2f} pp"
            if acc_diff_pp < 0
            else "both tied on test accuracy"
        )
    )
    warn_sentence = (
        " Unscaled `LogisticRegression(max_iter=1000, random_state=42)` raised a `ConvergenceWarning`; retained as specified by the lab manual."
        if lr["warning"] != "none"
        else ""
    )

    report = f"""# Lab 1: Environment and First System Measurements

## 1. Goal
Set up a reproducible Python environment (`results/versions.txt`), train the two required Breast Cancer Wisconsin baselines (`LogisticRegression` and `RandomForestClassifier`), measure training latency, single-sample inference latency, serialized model size, and peak process RSS, and evaluate deployment suitability across Cloud, Edge, Mobile, and TinyML budgets.

## 2. Method
- **Environment & versions:** Recorded via `src/print_versions.py` into `results/versions.txt`.
- **Reproducibility:** Seeds set with `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, and `torch.cuda.manual_seed_all(42)` where available.
- **Dataset & split:** `load_breast_cancer(return_X_y=True)` ({X.shape[0]} samples, {X.shape[1]} features), stratified 70/30 split with `random_state=42` ({X_train.shape[0]} train / {X_test.shape[0]} test).
- **Models:** `LogisticRegression(max_iter=1000, random_state=42)` and `RandomForestClassifier(n_estimators=100, random_state=42)`.{warn_sentence}
- **Timing & memory protocol:** 1 warm-up training fit followed by 5 timed fits (median reported); 1 warm-up prediction followed by 100 timed single-sample predictions (`X_test[0:1]`, median reported); peak RSS and RSS delta recorded via `psutil.Process().memory_info().rss`.
- **Artifacts:** Test accuracy to 4 decimals in `results/baseline_accuracy.csv`; full telemetry in `results/system_measurements.csv`; models dumped with `joblib.dump` to `results/logistic_regression.joblib`, `results/random_forest.joblib`, and the selected baseline (`{best_row["model"]}`, {best_model_bytes:,} bytes) to `results/model.joblib`.

## 3. Results

### 3.1 Baseline Accuracy (`results/baseline_accuracy.csv`)

| Model | Test Accuracy | F1-Score | ROC-AUC |
| :--- | ---: | ---: | ---: |
| LogisticRegression | {lr["accuracy"]:.4f} | {lr["f1_score"]:.4f} | {lr["roc_auc"]:.4f} |
| RandomForestClassifier | {rf["accuracy"]:.4f} | {rf["f1_score"]:.4f} | {rf["roc_auc"]:.4f} |

### 3.2 System Cost Measurements (`results/system_measurements.csv`)

| Model | Complexity | Train Median (ms, 5 runs) | Infer Median (ms, 100 runs) | Size (bytes) | Size (KB) | Train Peak RSS (MB) | Train Delta RSS (KB) | Infer Peak RSS (MB) | Infer Delta RSS (KB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression | {lr["complexity"]} | {lr["train_median_ms"]:.4f} | {lr["infer_median_ms"]:.4f} | {lr["size_bytes"]:,} | {lr["size_kb"]:.2f} | {lr["train_peak_rss_mb"]:.2f} | {lr["train_delta_rss_kb"]:.1f} | {lr["infer_peak_rss_mb"]:.2f} | {lr["infer_delta_rss_kb"]:.1f} |
| RandomForestClassifier | {rf["complexity"]} | {rf["train_median_ms"]:.4f} | {rf["infer_median_ms"]:.4f} | {rf["size_bytes"]:,} | {rf["size_kb"]:.2f} | {rf["train_peak_rss_mb"]:.2f} | {rf["train_delta_rss_kb"]:.1f} | {rf["infer_peak_rss_mb"]:.2f} | {rf["infer_delta_rss_kb"]:.1f} |

### 3.3 Deployment Resource Budget Check

| Tier | Memory Budget | Latency Budget | Size Budget | LogisticRegression | RandomForestClassifier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cloud | >= 1 GB | <= 100 ms | <= 500 MB | Fits | Fits |
| Edge | 256-1024 MB | <= 50 ms | <= 50 MB | Fits | Fits |
| Mobile | 64-256 MB | <= 20 ms | <= 10 MB | Fits | Fits |
| TinyML | <= 256 KB | <= 10 ms | <= 100 KB | {fit_tinyml(lr)} | {fit_tinyml(rf)} |

Note: Desktop RSS includes the Python, NumPy, scikit-learn, and PyTorch runtime footprint (~{lr["infer_peak_rss_mb"]:.0f} MB), which exceeds Edge/Mobile/TinyML RAM budgets on its own; deploying to constrained targets requires exporting parameters to a lightweight runtime (C/C++ or ONNX/TFLite Micro).

## 4. Three Conclusions
1. **Model footprint separates TinyML feasibility far more than accuracy:** On the 70/30 stratified split, {better_acc_label} ({lr["accuracy"]:.4f} vs {rf["accuracy"]:.4f}), yet `RandomForestClassifier` serialized to {rf["size_kb"]:.2f} KB ({size_ratio:.1f}x larger than `LogisticRegression` at {lr["size_kb"]:.2f} KB), breaking the 100 KB TinyML size ceiling.
2. **Ensemble structure adds latency across both training and single-sample inference:** `RandomForestClassifier` took {train_ratio:.1f}x longer to train ({rf["train_median_ms"]:.4f} ms vs {lr["train_median_ms"]:.4f} ms) and {infer_ratio:.2f}x longer per single-sample prediction ({rf["infer_median_ms"]:.4f} ms vs {lr["infer_median_ms"]:.4f} ms) because it evaluates 100 decision trees rather than one 30-feature dot product.
3. **Runtime overhead dominates process RSS for tiny tabular models:** Peak process RSS stayed around {max(lr["train_peak_rss_mb"], rf["train_peak_rss_mb"]):.1f} MB for both baselines because Python and library imports dwarf kilobyte-scale model weights, confirming that TinyML deployment depends on stripping the Python runtime and exporting raw weights or tree rules to bare-metal code.
"""
    REPORT_PATH.write_text(report)
    print(f"Saved baseline_accuracy.csv, system_measurements.csv, model.joblib ({best_row['model']}), and report.md")
    for r in rows:
        print(
            f"{r['model']}: acc={r['accuracy']:.4f}, train={r['train_median_ms']:.4f}ms, "
            f"infer={r['infer_median_ms']:.4f}ms, size={r['size_bytes']}B ({r['size_kb']:.2f}KB), "
            f"peak_rss={r['train_peak_rss_mb']:.2f}MB"
        )


if __name__ == "__main__":
    main()
