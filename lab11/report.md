# Lab 11 Report: Baseline Audit & Corruption-Invariance Hardening

## 1. Objective
Audit the deployed Azerbaijani cuisine classifier (`MobileNetV2 + KD`, 5-fold CV, `n=318`) across synthetic corruptions, per-class metrics, confidence calibration, and image-statistic slices (`lab11/src/project_audit.py`), then apply a targeted hardening intervention (`lab11/src/project_harden.py`) and compare baseline vs. hardened **static INT8 QDQ ONNX** models apples-to-apples while preserving the `<= 5 MB` size and `<= 50 ms` 1-thread CPU latency budgets.

## 2. Baseline Audit Findings (`project_audit.py`)
Auditing `student_kd_f{0..4}_s42.pt` (PyTorch FP32, `n=318`, `device=mps`) established:
- **Clean OOF:** `88.68%` accuracy (`282/318`, `36` errors), `87.02%` macro-F1.
- **Fold variance:** `f0=84.4% (10/64)`, `f1=92.2% (5/64)`, `f2=85.9% (9/64)`, `f3=90.5% (6/63)`, `f4=90.5% (6/63)`.
- **Single-artifact check:** `project/models/final_student_mobilenetv2_int8.onnx` (`2.48 MB` reported; `~2.48 MiB` / `2.60 MB` decimal) scored fold-0 `clean=84.38%` (`f1=80.60%`), `noise0.1=84.38%`, `blur2=82.81%`, `dark0.5=85.94%`, `jpeg10=82.81%`.
- **Top corruption weakness:** Gaussian noise `sigma=0.20` cut accuracy by `-11.64 pp` (`88.68% -> 77.04%`, F1 `77.16%`), ahead of brightness `1.50` (`84.91%`, `-3.77 pp`), brightness `0.50` (`85.53%`, `-3.15 pp`), blur `r=2.0` (`85.85%`, `-2.83 pp`), and JPEG `q=10` (`87.42%`, `-1.26 pp`).
- **Top class/slice weaknesses:**
  - `kebabs`: `13/48` errors (`P=0.7955`, `R=0.7292`, `F1=0.7609`), with `12` misclassified as `dolma`.
  - `plov`: `11/45` errors (`P=0.8718`, `R=0.7556`, `F1=0.8095`), with `8` misclassified as `soups`.
  - High sharpness/clutter (`[0.0059, 0.0415]`): `80.2%` (`21/106` errors) vs. mid (`93.4%`) and low (`92.5%`).
  - Low brightness (`[0.1479, 0.4511]`): `84.0%` (`17/106` errors) vs. mid (`92.5%`).
  - Low saturation (`[0.0607, 0.3611]`): `84.9%` (`16/106` errors) vs. high (`93.4%`).
- **Calibration:** `16/36` errors occurred at `>= 0.80` confidence (`mean_err_conf=0.7497`, `mean_ok_conf=0.9365`).

*Artifacts:* `lab11/results/project_audit_before.json`, `lab11/results/project_audit_before.png`.

## 3. Hardening Intervention (`project_harden.py`)
All 5 folds were hardened from `project/models/student_kd_f{0..4}_s42.pt` without modifying `project/` artifacts:
- **Dual-view corruption-invariance KD (`T=4.0`, `alpha=0.5`):** Fold-locked `ResNet-50` teacher processes clean crops; `MobileNetV2` student processes matching crops transformed by `ColorJitter(0.45, 0.30, 0.35, 0.04)` and random degradation (`35%` clean, `35%` Gaussian noise `sigma~U(0.03,0.22)`, `18%` Gaussian blur `r~U(0.5,2.0)`, `12%` JPEG `q in [10,50]`).
- **Re-balancing & calibration:** Inverse-frequency class weights (`pow=0.65`) and `label_smoothing=0.05` on the CE term, trained for `14` epochs (`batch_size=32`, `AdamW`, `backbone_lr=1.5e-4`, `head_lr=6e-4`, cosine decay to `1e-6`).
- **Fold training time / final loss:** `f0`: `69.9s` (`0.5266`), `f1`: `67.6s` (`0.5556`), `f2`: `66.6s` (`0.5228`), `f3`: `67.3s` (`0.5945`), `f4`: `66.7s` (`0.5940`). Total script runtime: `484.78s`.
- **Apples-to-apples INT8 quantization:** Both baseline and hardened checkpoints for all 5 folds were exported to ONNX and statically quantized (QDQ, `per_channel=True`, `QUInt8` activations, `QInt8` weights, `MinMax` using 64 strictly train-only stratified images per fold).

## 4. Before vs. After Results (5-Fold OOF Static INT8 ONNX, `n=318`)

### 4.1 Clean & Corruption Stress Tests

| Condition | Baseline INT8 Acc (F1) | Hardened INT8 Acc (F1) | Delta Acc (F1) |
| :--- | :---: | :---: | :---: |
| Clean | 88.36% (86.60%) | 88.05% (86.20%) | -0.31 pp (-0.40 pp) |
| Noise `sigma=0.05` | 87.42% (85.45%) | 88.36% (86.69%) | +0.94 pp (+1.24 pp) |
| Noise `sigma=0.10` | 85.22% (83.57%) | 88.36% (86.34%) | +3.14 pp (+2.77 pp) |
| Noise `sigma=0.20` | 77.04% (77.00%) | 85.85% (84.23%) | **+8.81 pp (+7.23 pp)** |
| Blur `r=1.0` | 88.05% (85.76%) | 87.74% (85.89%) | -0.31 pp (+0.13 pp) |
| Blur `r=2.0` | 86.48% (83.27%) | 87.74% (86.01%) | +1.26 pp (+2.74 pp) |
| Brightness `0.50` | 85.22% (82.14%) | 87.74% (85.29%) | +2.52 pp (+3.15 pp) |
| Brightness `0.75` | 88.05% (85.80%) | 89.31% (87.51%) | +1.26 pp (+1.71 pp) |
| Brightness `1.25` | 86.79% (84.74%) | 87.11% (85.09%) | +0.32 pp (+0.35 pp) |
| Brightness `1.50` | 84.91% (82.01%) | 83.65% (80.81%) | -1.26 pp (-1.20 pp) |
| JPEG `q=50` | 87.11% (84.92%) | 88.36% (86.52%) | +1.25 pp (+1.60 pp) |
| JPEG `q=20` | 88.36% (86.45%) | 88.68% (86.85%) | +0.32 pp (+0.40 pp) |
| JPEG `q=10` | 87.74% (85.77%) | 88.36% (86.91%) | +0.62 pp (+1.14 pp) |
| **Mean (12 corruptions)** | **86.03% (83.91%)** | **87.60% (85.68%)** | **+1.57 pp (+1.77 pp)** |

- Worst-case accuracy rose from **`77.04%`** (`-11.32 pp` drop at `noise=0.20`) to **`83.65%`** (`-4.40 pp` drop at `brightness=1.50`), a **`+6.61 pp`** gain in worst-case robustness.
- At `noise=0.20`, hardening rescued **28 images** (`245/318 -> 273/318`).

### 4.2 Error Distribution, Calibration & Image-Statistic Slices (INT8 OOF)

| Slice / Metric | Baseline INT8 | Hardened INT8 | Delta |
| :--- | :---: | :---: | :---: |
| Total clean errors / hi-conf (`>=0.80`) | `37` / `17` | `38` / `15` | `+1` err / `-2` hi-conf |
| Mean error confidence | `0.7477` | `0.7402` | `-0.0075` |
| `kebabs` recall / F1 (`n=48`) | `72.9%` / `0.761` (`13` err) | `77.1%` / `0.787` (`11` err) | `+4.2 pp` / `+0.026` |
| `soups` recall / F1 (`n=80`) | `93.8%` / `0.926` (`5` err) | `95.0%` / `0.932` (`4` err) | `+1.2 pp` / `+0.006` |
| `dolma` / `pakhlava` / `plov` recall | `96.5%` / `80.0%` / `80.0%` | `94.8%` / `76.7%` / `77.8%` | `-1.7` / `-3.3` / `-2.2 pp` |
| `sharpness_lapvar` high (`n=106`) | `80.2%` (`21` err) | `83.0%` (`18` err) | **`+2.8 pp` (`-3` err)** |
| `sharpness_lapvar` low / mid | `92.5%` / `92.5%` (`8` / `8` err) | `90.6%` / `90.6%` (`10` / `10` err) | `-1.9 pp` / `-1.9 pp` |
| `mean_brightness` low / mid / high | `84.0%` / `92.5%` / `88.7%` | `83.0%` / `92.5%` / `88.7%` | `-1.0 pp` / `0.0` / `0.0` |
| `contrast_std` low / mid / high | `94.3%` / `85.9%` / `84.9%` | `92.5%` / `86.8%` / `84.9%` | `-1.8 pp` / `+0.9` / `0.0` |
| `mean_saturation` low / mid / high | `84.9%` / `86.8%` / `93.4%` | `84.9%` / `86.8%` / `92.5%` | `0.0` / `0.0` / `-0.9 pp` |

Confusion matrices (`['dolma', 'kebabs', 'pakhlava', 'plov', 'soups']`):
- Baseline INT8: `[[111, 4, 0, 0, 0], [12, 35, 0, 1, 0], [3, 1, 24, 1, 1], [1, 2, 0, 36, 6], [0, 2, 0, 3, 75]]`
- Hardened INT8: `[[109, 6, 0, 0, 0], [10, 37, 0, 1, 0], [4, 1, 23, 1, 1], [2, 2, 0, 35, 6], [0, 0, 0, 4, 76]]`

Notable quantization observation: static INT8 quantization dropped `pakhlava` (`n=30`) recall from `86.67%` (FP32, `26/30`) to `80.0%` (baseline INT8, `24/30`) and `76.7%` (hardened INT8, `23/30`).

## 5. Deployment Budget Verification

| Check | Budget | Baseline INT8 | Hardened INT8 | Status |
| :--- | :---: | :---: | :---: | :---: |
| Mean serialized INT8 ONNX size | `<= 5.0 MB` | `2.60 MB` | `2.60 MB` | **PASS** |
| Single-thread CPU p50 latency (fold 0) | `<= 50.0 ms` | `4.76 ms` | `4.82 ms` | **PASS** |

*Note: `lab11/results/student_kd_hardened_f0_s42_int8.onnx` and `student_kd_hardened_f0_s42.pt` are staged separately in `lab11/results/` so `project/` stays intact as the reproducible Labs 01–10 baseline.*

## 6. Key Takeaways & Next Steps
1. **What worked:** Dual-view corruption-invariance KD strongly improved robustness (`+8.81 pp` at `noise=0.20`, `+2.52 pp` at `brightness=0.50`, `+1.26 pp` at `blur=2.0`, `+1.57 pp` mean across all 12 corruptions), boosted `kebabs` (`+4.2 pp` recall) and high-sharpness clutter (`+2.8 pp`), and cut high-confidence errors (`17 -> 15`).
2. **Trade-offs to address next:** Clean accuracy dipped by 1 image (`-0.31 pp`), `brightness=1.50` regressed `-1.26 pp` (add explicit overexposure/gamma/clipping augmentation), and `pakhlava` (`n=30`) remains vulnerable to both low support and `MinMax` static INT8 quantization (test `Entropy`/`Percentile` calibration or QAT and collect more `kebabs`, `plov`, and `pakhlava` samples).
3. **Validation gap:** Repeat hardening across multiple seeds (`42, 43, 44`) to separate true gains from 1–2 image (`0.31–0.63 pp`) fold noise before overwriting `project/models/final_student_mobilenetv2_int8.onnx`.

*Artifacts:* `lab11/results/project_harden_comparison.json`, `lab11/results/project_harden_comparison.png`, `lab11/results/student_kd_hardened_f0_s42.pt`, `lab11/results/student_kd_hardened_f0_s42_int8.onnx`.
