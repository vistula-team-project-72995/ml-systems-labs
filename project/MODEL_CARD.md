# Model Card — Azerbaijani Cuisine Mobile Classifier (`MobileNetV2` INT8)

**Artifact:** `project/models/final_student_mobilenetv2_int8.onnx` (fold 0, seed 42; metrics below are 5-fold × 3-seed CV)  
**Selected Variant:** `student_mobilenetv2_int8_kd` | **Author:** Umud Kalbizada (72995) — `CII5SE039CI` Group 01

## 1. Overview & Intended Use
- **Task:** 5-class food classification (`dolma, kebabs, pakhlava, plov, soups`).
- **Architecture:** `MobileNetV2` (`2,230,277` params, `10.55×` fewer than `ResNet-50`'s `23,518,277`).
- **Pipeline:** Fine-tuned `ResNet-50` teacher → KD (`T=4.0`, `α=0.5`) into `MobileNetV2` → static INT8 QDQ (`per_channel=True`, `QUInt8` activations, `QInt8` weights, `MinMax` on 64 train-only images/fold).
- **Intended / out-of-scope:** Offline coursework prototype on CPU/mobile-class hardware. Not for dietary/allergy safety, non-food/OOD scenes (no rejection class), or commercial release without licensed phone-camera data.

## 2. Metrics (5-Fold CV, ONNX Runtime CPU)
- **Accuracy (`n=15`):** `87.65% ± 3.80%` | **Macro-F1:** `85.56% ± 4.41%`
- **Size:** `2.60 MB` (`2.48 MiB`) — **PASS** (`≤ 5 MB`, `36.2×` smaller than teacher)
- **Latency (`batch=1, 224×224`, 100 runs):** 1-thread p50 `3.64 ms` (`p95=3.66`, `p99=3.67`) — **PASS** (`≤ 50 ms`, `26.5×` faster); default-threads p50 `1.54 ms`
- **Gap vs. teacher:** `-2.29 ± 5.71 pp` acc, `-2.66 ± 7.13 pp` macro-F1 — **MISS** (`0.29 pp` past `-2.00 pp` limit)
- **90% target:** **MISS** (`87.65%` vs. `90.00%`; teacher: `89.94%`)

### Per-Class Performance (OOF `n=318`, seed 42, `37` errors)
| Class | Support | Teacher Prec | Teacher Rec | Teacher F1 | Final INT8 Prec | Final INT8 Rec | Final INT8 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dolma | 115 | 90.1% | 94.8% | 92.4% | 87.4% | 96.5% | 91.7% |
| kebabs | 48 | 81.6% | 83.3% | 82.5% | 79.5% | 72.9% | 76.1% |
| pakhlava | 30 | 100.0% | 83.3% | 90.9% | 100.0% | 80.0% | 88.9% |
| plov | 45 | 94.4% | 75.6% | 84.0% | 87.8% | 80.0% | 83.7% |
| soups | 80 | 89.7% | 97.5% | 93.4% | 91.5% | 93.8% | 92.6% |

## 3. Caveats & Usage
- Leakage-controlled: pHash dedup before splitting, fold-locked teachers, final-epoch eval (no val peeking), train-only calibration.
- High variance from `n=318` (`±3.80%`); static `MinMax` INT8 cost `0.52 pp` on the KD student.
- Latency measured on Apple Silicon ARM64 CPU via ONNX Runtime — real mid-range phones will differ.
- **Input:** float32 `input` `[1, 3, 224, 224]` (RGB resize 256, center-crop 224, `[0,1]`, ImageNet norm). **Output:** `logits` `[1, 5]` ordered `['dolma', 'kebabs', 'pakhlava', 'plov', 'soups']`.
