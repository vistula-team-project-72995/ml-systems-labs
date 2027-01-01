# Lab 4: Leakage-Free Data Pipeline and Feature Engineering (UCI Adult)

## 1. Goal
Build a modular, leakage-free tabular ETL and feature-engineering pipeline for the UCI Adult Census Income dataset (`fetch_openml(name="adult", version=2)`), audit domain bounds and conflicting duplicate labels without silent row dropping, and measure the impact of derived features on a linear baseline.

## 2. Method
- **Environment & seed:** Package versions saved in `results/versions.txt`. Stratified 70/30 split and both `LogisticRegression(max_iter=1000)` fits in `src/main_pipeline.py` use `random_state=42` (logged with SHA-256 dataset hashes in `results/pipeline_config.yaml`).
- **Dataset (`results/data_card.md`, `results/validation_report.md`):** UCI Adult (`OpenML v2`, CC BY 4.0), `48,842` rows across `14` input features (`6` numerical: `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`; `8` categorical: `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`). Domain bounds verified (`age`: 17–90, `hours-per-week`: 1–99); `5` conflicting duplicate feature combinations flagged without silent deletion.
- **Leakage prevention:** Split runs strictly before deduplication and cleaning. Deduplication is applied only to the training partition. `VectorizedTransformer` (`src/vector_ops.py`, serialized to `results/preprocessor.joblib`), `OneHotEncoder(handle_unknown="ignore")`, and `StandardScaler` are all fit exclusively on training data.
- **Feature engineering:** Adds two derived numerical columns (`capital_net` and `hours_per_age`) to the 6 base numerical columns (`6 -> 8` numeric features plus one-hot encoded categoricals).
- **Artifacts:** `results/benchmark_results.json`, `results/pipeline_config.yaml`, `results/preprocessor.joblib`, `results/data_card.md`, and `results/validation_report.md`.

## 3. Results

| Metric | Base Model (`6` num + OHE) | Engineered Model (`8` num + OHE) | Delta (pp) | Relative Change (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Test Accuracy** | 85.59% | 85.85% | +0.26 pp | +0.30% |
| **F1-Score (`>50K`)** | 66.58% | 67.12% | +0.54 pp | +0.81% |
| **Precision (`>50K`)** | 74.81% | 75.55% | +0.74 pp | — |
| **Recall (`>50K`)** | 59.98% | 60.38% | +0.40 pp | — |

## 4. Three Conclusions
1. **Simple domain features improve the minority-class trade-off:** Adding `capital_net` and `hours_per_age` raised test accuracy by `+0.26 pp` (`85.59%` to `85.85%`) and lifted positive-class F1 by `+0.54 pp` (`66.58%` to `67.12%`), with precision rising from `74.81%` to `75.55%` and recall from `59.98%` to `60.38%`.
2. **Pre-split auditing surfaces real data defects safely:** Auditing before transformation verified physical bounds (`age` 17–90, `hours-per-week` 1–99) and exposed `5` duplicate feature combinations with conflicting income labels without silently discarding evaluation records.
3. **Train-only fitting and dataset hashing enforce reproducibility:** Splitting before deduplication, freezing `StandardScaler`/`OneHotEncoder` parameters from the training fold, and recording SHA-256 digests in `results/pipeline_config.yaml` guard against preprocessing leakage and silent data drift.
