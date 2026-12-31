# Individual Project Report: Compact Azerbaijani Dish Classifier

**Student:** Umud Kalbizada (ID: 72995) | **Course:** Machine Learning (`CII5SE039CI`), Group 01  
**Dataset:** `ARMammadli/azerbaijani-cuisine` (`324` raw → `318` deduplicated images, 5 classes)  
**Training:** Apple Silicon `mps` (`1671.9s`) | **Benchmark:** ONNX Runtime CPU (`batch=1, 224×224`, 20 warm-up + 100 runs)

## 1. Summary & Budget Verification
| Requirement | Target | Measured (`student_mobilenetv2_int8_kd`) | Status |
|---|---|---:|---|
| Model size | `≤ 5.00 MB` | `2.60 MB` (`2.48 MiB`) | **PASS** (`36.2×` vs. teacher) |
| CPU latency (p50) | `≤ 50.00 ms` | `3.64 ms` (1t) / `1.54 ms` (def-t) | **PASS** (`26.5×` vs. teacher) |
| Gap vs. teacher | `≥ -2.00 pp` | `-2.29 pp` | **MISS** (`0.29 pp` past cap) |
| Accuracy target | `≥ 90.00%` | `87.65% ± 3.80%` | **MISS** (teacher: `89.94%`) |

FP32 students passed the `-2 pp` gap (`-1.36` no KD, `-1.78` +KD); static `MinMax` INT8 pushed it just past `-2 pp`.

## 2. Dataset Audit & Setup
- pHash (`d ≤ 6`) removed `6` near-duplicates (`4` crossed original splits), leaving `318` images in stratified 5-fold CV (`splits/splits.json`, seed `42`). See [`data_card.md`](data_card.md) and [`model_card.md`](model_card.md).
- Dropped optional Wikimedia Baku landmarks; skipped extra dish photos since teacher (`89.94%`) stayed below the 97% ceiling trigger; used ImageNet normalization for pretrained backbones.
- **Models:** Frozen `MobileNetV2` linear probe; `ResNet-50` teacher (`23,518,277` params, 3+12 epochs); `MobileNetV2` students (`2,230,277` params, 5 folds × 3 seeds, 3+17 epochs) with/without KD (`T=4.0, α=0.5`); ONNX opset 17 (`parity=3.34e-06` teacher, `1.00e-05` student); static INT8 QDQ on `64` train-only images/fold.

![Class distribution raw vs deduplicated](results/class_distribution.png)

## 3. Results & Key Findings
| Model | Format | Runs | Acc (%) | Macro-F1 (%) | Size (MB) | 1t p50 (ms) | def-t p50 (ms) | Δ Acc (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Linear probe (frozen MobileNetV2) | sklearn | 5 | 86.82 ± 4.58 | 85.97 ± 5.37 | N/A | N/A | N/A | -3.12 |
| Teacher ResNet-50 | FP32 ONNX | 5 | 89.94 ± 4.08 | 88.22 ± 5.08 | 93.99 | 96.61 | 33.36 | +0.00 |
| Student MobileNetV2 (no KD) | FP32 ONNX | 15 | 88.58 ± 3.41 | 86.75 ± 3.66 | 8.89 | 10.71 | 4.60 | -1.36 |
| Student MobileNetV2 (+KD) | FP32 ONNX | 15 | 88.16 ± 2.92 | 86.19 ± 3.20 | 8.89 | 10.70 | 4.59 | -1.78 |
| Student MobileNetV2 (no KD) | INT8 QDQ | 15 | 87.64 ± 3.75 | 85.59 ± 4.22 | 2.60 | 3.63 | 1.54 | -2.30 |
| **Student MobileNetV2 (+KD, final)** | **INT8 QDQ** | 15 | 87.65 ± 3.80 | 85.56 ± 4.41 | **2.60** | **3.64** | **1.54** | -2.29 |

| Student variant | Δ Acc vs. Teacher (pp) | Δ Macro-F1 vs. Teacher (pp) |
|---|---:|---:|
| MobileNetV2 FP32 (no KD) | -1.36 ± 4.50 | -1.47 ± 5.26 |
| MobileNetV2 FP32 (+KD) | -1.78 ± 4.82 | -2.02 ± 6.09 |
| MobileNetV2 INT8 (no KD) | -2.30 ± 4.53 | -2.63 ± 5.19 |
| MobileNetV2 INT8 (+KD) | -2.29 ± 5.71 | -2.66 ± 7.13 |

![5-fold CV ablation metrics](results/ablation_metrics.png)
![Accuracy vs serialized model size](results/budget_tradeoff.png)
![CPU latency comparison](results/latency_comparison.png)

1. **Transfer learning:** Fine-tuning gained `+3.12 pp` (`ResNet-50`) and `+1.76 pp` (`MobileNetV2` no KD) over the `86.82%` linear probe.
2. **Distillation:** Fixed `T=4.0, α=0.5` did not raise mean FP32 accuracy (`-0.42 pp`) but reduced variance (`3.41% → 2.92%`). Under INT8, `+KD` and `no KD` tied (`+0.00 pp`).
3. **Quantization:** Shrank `MobileNetV2` `3.42×` (`8.89 → 2.60 MB`, `36.2×` vs. teacher) and sped up 1t CPU `2.94×` (`10.70 → 3.64 ms`, `26.5×` vs. teacher) for `-0.52 pp` (+KD) / `-0.94 pp` (no KD).

## 4. Error Analysis (OOF `n=318`, seed 42)
Teacher OOF: `89.94%` | Final INT8 (`kd`): `88.36%` (`37` errors logged in `results/error_samples.csv`).

| Class | Support | Teacher Prec | Teacher Rec | Teacher F1 | Final INT8 Prec | Final INT8 Rec | Final INT8 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dolma | 115 | 90.1% | 94.8% | 92.4% | 87.4% | 96.5% | 91.7% |
| kebabs | 48 | 81.6% | 83.3% | 82.5% | 79.5% | 72.9% | 76.1% |
| pakhlava | 30 | 100.0% | 83.3% | 90.9% | 100.0% | 80.0% | 88.9% |
| plov | 45 | 94.4% | 75.6% | 84.0% | 87.8% | 80.0% | 83.7% |
| soups | 80 | 89.7% | 97.5% | 93.4% | 91.5% | 93.8% | 92.6% |

| True → Predicted | Count |
|---|---:|
| kebabs → dolma | 12 |
| plov → soups | 6 |
| dolma → kebabs | 4 |
| pakhlava → dolma | 3 |
| soups → plov | 3 |
| plov → kebabs | 2 |
| soups → kebabs | 2 |
| kebabs → plov | 1 |

![Confusion matrices teacher vs final INT8 student](results/confusion_matrices.png)

- `pakhlava` held **100.0% precision** in both models despite only 30 images. `kebabs` dropped sharpest (`83.3% → 72.9%` recall).

## 5. Next Steps & Reproducibility
- Test `Entropy`/`Percentile` calibration or QAT to close the `0.29 pp` gap; sweep `(T, α)` inside inner training folds; add licensed phone photos (esp. `kebabs`/`plov`/`pakhlava`) + rejection class; benchmark on-device (CoreML / TFLite / ORT Mobile).
- Re-run: `prepare_data.py` → `train_models.py` → `export_quantize_bench.py` → `generate_docs.py` inside `project/src/`. Raw data, `.pt` checkpoints, teacher ONNX, and `results/sample_grid.png` are gitignored.
