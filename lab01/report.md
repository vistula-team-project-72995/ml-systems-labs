# Lab 1: Environment and First System Measurements

## 1. Goal
Set up a reproducible Python environment (`results/versions.txt`), train the two required Breast Cancer Wisconsin baselines (`LogisticRegression` and `RandomForestClassifier`), measure training latency, single-sample inference latency, serialized model size, and peak process RSS, and evaluate deployment suitability across Cloud, Edge, Mobile, and TinyML budgets.

## 2. Method
- **Environment & versions:** Recorded via `src/print_versions.py` into `results/versions.txt`.
- **Reproducibility:** Seeds set with `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, and `torch.cuda.manual_seed_all(42)` where available.
- **Dataset & split:** `load_breast_cancer(return_X_y=True)` (569 samples, 30 features), stratified 70/30 split with `random_state=42` (398 train / 171 test).
- **Models:** `LogisticRegression(max_iter=1000, random_state=42)` and `RandomForestClassifier(n_estimators=100, random_state=42)`. Unscaled `LogisticRegression(max_iter=1000, random_state=42)` raised a `ConvergenceWarning`; retained as specified by the lab manual.
- **Timing & memory protocol:** 1 warm-up training fit followed by 5 timed fits (median reported); 1 warm-up prediction followed by 100 timed single-sample predictions (`X_test[0:1]`, median reported); peak RSS and RSS delta recorded via `psutil.Process().memory_info().rss`.
- **Artifacts:** Test accuracy to 4 decimals in `results/baseline_accuracy.csv`; full telemetry in `results/system_measurements.csv`; models dumped with `joblib.dump` to `results/logistic_regression.joblib`, `results/random_forest.joblib`, and the selected baseline (`LogisticRegression`, 1,103 bytes) to `results/model.joblib`.

## 3. Results

### 3.1 Baseline Accuracy (`results/baseline_accuracy.csv`)

| Model | Test Accuracy | F1-Score | ROC-AUC |
| :--- | ---: | ---: | ---: |
| LogisticRegression | 0.9415 | 0.9545 | 0.9876 |
| RandomForestClassifier | 0.9357 | 0.9488 | 0.9913 |

### 3.2 System Cost Measurements (`results/system_measurements.csv`)

| Model | Complexity | Train Median (ms, 5 runs) | Infer Median (ms, 100 runs) | Size (bytes) | Size (KB) | Train Peak RSS (MB) | Train Delta RSS (KB) | Infer Peak RSS (MB) | Infer Delta RSS (KB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression | 31 params | 46.6440 | 0.0206 | 1,103 | 1.08 | 280.30 | 32.0 | 280.39 | 0.0 |
| RandomForestClassifier | 3138 nodes (100 trees) | 66.9286 | 0.9980 | 290,905 | 284.09 | 281.94 | 976.0 | 282.02 | 64.0 |

### 3.3 Deployment Resource Budget Check

| Tier | Memory Budget | Latency Budget | Size Budget | LogisticRegression | RandomForestClassifier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cloud | >= 1 GB | <= 100 ms | <= 500 MB | Fits | Fits |
| Edge | 256-1024 MB | <= 50 ms | <= 50 MB | Fits | Fits |
| Mobile | 64-256 MB | <= 20 ms | <= 10 MB | Fits | Fits |
| TinyML | <= 256 KB | <= 10 ms | <= 100 KB | Conditional fit (size & latency pass; requires C/MCU port without Python RSS) | Does not fit (exceeds 100 KB model size budget) |

Note: Desktop RSS includes the Python, NumPy, scikit-learn, and PyTorch runtime footprint (~280 MB), which exceeds Edge/Mobile/TinyML RAM budgets on its own; deploying to constrained targets requires exporting parameters to a lightweight runtime (C/C++ or ONNX/TFLite Micro).

## 4. Three Conclusions
1. **Model footprint separates TinyML feasibility far more than accuracy:** On the 70/30 stratified split, Logistic Regression led by 0.58 pp (0.9415 vs 0.9357), yet `RandomForestClassifier` serialized to 284.09 KB (263.7x larger than `LogisticRegression` at 1.08 KB), breaking the 100 KB TinyML size ceiling.
2. **Ensemble structure adds latency across both training and single-sample inference:** `RandomForestClassifier` took 1.4x longer to train (66.9286 ms vs 46.6440 ms) and 48.39x longer per single-sample prediction (0.9980 ms vs 0.0206 ms) because it evaluates 100 decision trees rather than one 30-feature dot product.
3. **Runtime overhead dominates process RSS for tiny tabular models:** Peak process RSS stayed around 281.9 MB for both baselines because Python and library imports dwarf kilobyte-scale model weights, confirming that TinyML deployment depends on stripping the Python runtime and exporting raw weights or tree rules to bare-metal code.
