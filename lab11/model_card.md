# Model Card: Hardened MobileNetV2 INT8 (Azerbaijani Cuisine Classifier)

## Model Details
- **Model name / staged artifact:** `student_kd_hardened_f0_s42_int8.onnx` (staged in `lab11/results/` to preserve reproducible Labs 01–10 and `project/` artifacts)
- **Baseline reference:** `project/models/final_student_mobilenetv2_int8.onnx` (built from `student_kd_f{0..4}_s42.pt`)
- **Architecture:** MobileNetV2 student (5-class classifier, `224x224` RGB input, ImageNet normalization)
- **Distillation teacher:** Fold-locked ResNet-50 (`project/models/teacher_resnet50_f{0..4}.pt`) evaluated on clean views during hardening
- **Quantization:** ONNX Runtime static INT8 QDQ (`per_channel=True`, `QUInt8` activations, `QInt8` weights, `MinMax` calibration using 64 train-only stratified images per fold)
- **Serialized size (mean across 5 folds):** `2.60 MB` decimal (`~2.48 MiB` binary; `project_audit.py` reported fold-0 baseline as `2.48 MB`) — **PASS** (`<= 5.0 MB` budget)
- **Inference latency (fold 0, CPU, 1 thread, batch=1, 224x224):** `4.82 ms` median (baseline: `4.76 ms`, `+0.06 ms` / `+1.26%`) — **PASS** (`<= 50.0 ms` budget)
- **Hardening recipe (`lab11/src/project_harden.py`):**
  - 14 fine-tuning epochs per fold (`batch_size=32`, AdamW, `weight_decay=1e-2`, CosineAnnealingLR to `1e-6`, `backbone_lr=1.5e-4`, `head_lr=6e-4`, `seed=42 + 10*fold`)
  - Dual-view corruption-invariance KD (`T=4.0`, `alpha=0.5`): clean view to teacher, degraded view to student (`ColorJitter(0.45, 0.30, 0.35, 0.04)` + `35%` clean / `35%` Gaussian noise `sigma~U(0.03,0.22)` / `18%` Gaussian blur `r~U(0.5,2.0)` / `12%` JPEG `q in [10,50]`)
  - Class-weighted CE (`power=0.65`) with `label_smoothing=0.05`
  - Final training losses by fold: `f0=0.5266`, `f1=0.5556`, `f2=0.5228`, `f3=0.5945`, `f4=0.5940`

## Intended Use & Out-of-Scope
- **Intended use:** Lightweight, offline CPU classification of single-dish photos across 5 Azerbaijani cuisine classes (`dolma`, `kebabs`, `pakhlava`, `plov`, `soups`), particularly mobile or user-uploaded images subject to sensor noise, moderate dim lighting, motion blur, or JPEG re-compression.
- **Out-of-scope / not validated:** Multi-dish plates, non-listed cuisines, food safety/allergen detection, portion/calorie estimation, extreme overexposure (`brightness >= 1.5x`), or cross-dataset real-world shifts beyond the deduplicated 318-image dataset.

## Evaluation Data
- **Protocol:** 5-fold stratified cross-validation out-of-fold (OOF) evaluation across all `n=318` samples (`f0=64`, `f1=64`, `f2=64`, `f3=63`, `f4=63`).
- **Class support:** `dolma=115`, `kebabs=48`, `pakhlava=30`, `plov=45`, `soups=80`.
- **No leakage:** Hardening and static INT8 `MinMax` calibration use strictly train-fold samples (`fold != f`).
- **Artifact scope note:** Full 5-fold OOF metrics compare freshly exported fold-specific INT8 models (`5 folds x seed 42`). Only fold-0 hardened weights (`student_kd_hardened_f0_s42.pt` and `student_kd_hardened_f0_s42_int8.onnx`) are persisted to disk in `lab11/results/`.

## Performance Summary (5-Fold OOF Static INT8 ONNX, `n=318`)

| Condition | Baseline INT8 (Acc / F1) | Hardened INT8 (Acc / F1) | Delta (Acc / F1) |
| :--- | :---: | :---: | :---: |
| Clean | 88.36% / 86.60% (37 err) | 88.05% / 86.20% (38 err) | -0.31 pp / -0.40 pp |
| Noise `sigma=0.05` | 87.42% / 85.45% | 88.36% / 86.69% | +0.94 pp / +1.24 pp |
| Noise `sigma=0.10` | 85.22% / 83.57% | 88.36% / 86.34% | +3.14 pp / +2.77 pp |
| Noise `sigma=0.20` | 77.04% / 77.00% | 85.85% / 84.23% | +8.81 pp / +7.23 pp |
| Blur `r=1.0` | 88.05% / 85.76% | 87.74% / 85.89% | -0.31 pp / +0.13 pp |
| Blur `r=2.0` | 86.48% / 83.27% | 87.74% / 86.01% | +1.26 pp / +2.74 pp |
| Brightness `0.50` | 85.22% / 82.14% | 87.74% / 85.29% | +2.52 pp / +3.15 pp |
| Brightness `0.75` | 88.05% / 85.80% | 89.31% / 87.51% | +1.26 pp / +1.71 pp |
| Brightness `1.25` | 86.79% / 84.74% | 87.11% / 85.09% | +0.32 pp / +0.35 pp |
| Brightness `1.50` | 84.91% / 82.01% | 83.65% / 80.81% | -1.26 pp / -1.20 pp |
| JPEG `q=50` | 87.11% / 84.92% | 88.36% / 86.52% | +1.25 pp / +1.60 pp |
| JPEG `q=20` | 88.36% / 86.45% | 88.68% / 86.85% | +0.32 pp / +0.40 pp |
| JPEG `q=10` | 87.74% / 85.77% | 88.36% / 86.91% | +0.62 pp / +1.14 pp |
| **Mean (12 corruptions)** | **86.03% / 83.91%** | **87.60% / 85.68%** | **+1.57 pp / +1.77 pp** |

*Note: Prior to INT8 quantization, PyTorch FP32 `student_kd` (`seed=42`) achieved `88.68%` clean OOF accuracy (`282/318`, `36` errors), `87.02%` macro-F1, and `16/36` high-confidence errors (`mean_err_conf=0.7497`, `mean_ok_conf=0.9365`). Static INT8 quantization itself added 1 net clean error (`88.68% -> 88.36%`).*

## Per-Class Performance (INT8 OOF, `n=318`)

| Class | Support | Baseline P / R / F1 (Err) | Hardened P / R / F1 (Err) | Recall Delta |
| :--- | :---: | :---: | :---: | :---: |
| `dolma` | 115 | 0.874 / 0.965 / 0.917 (4) | 0.872 / 0.948 / 0.908 (6) | -1.7 pp |
| `kebabs` | 48 | 0.795 / 0.729 / 0.761 (13) | 0.804 / 0.771 / 0.787 (11) | +4.2 pp |
| `pakhlava` | 30 | 1.000 / 0.800 / 0.889 (6) | 1.000 / 0.767 / 0.868 (7) | -3.3 pp |
| `plov` | 45 | 0.878 / 0.800 / 0.837 (9) | 0.854 / 0.778 / 0.814 (10) | -2.2 pp |
| `soups` | 80 | 0.915 / 0.938 / 0.926 (5) | 0.916 / 0.950 / 0.932 (4) | +1.2 pp |

## Known Limitations & Failure Modes
1. **Minority-class visual confusions persist:** `kebabs -> dolma` (`10` errors, improved from `12`) and `plov -> soups` (`6` errors, unchanged) remain the largest error modes.
2. **Low-light & low-saturation slices:** Low-brightness (`[0.1479, 0.4511]`) accuracy is `83.0%` (`18/106` errors, vs. `84.0%` baseline) and low-saturation (`[0.0607, 0.3611]`) is `84.9%` (`16/106` errors, unchanged).
3. **Overexposure regression:** At `brightness=1.50`, accuracy dropped from `84.91%` to `83.65%` (`-1.26 pp`). Avoid deploying without checking bright/flash-lit photos.
4. **Small evaluation set & quantization sensitivity:** `pakhlava` has only `30` samples (each error moves recall by `3.3 pp`), and static INT8 quantization dropped `pakhlava` recall from `86.7%` (FP32) to `80.0%` (baseline INT8) / `76.7%` (hardened INT8).
5. **Single-seed hardening:** Hardening was evaluated on `seed=42` only; multi-seed variance has not yet been measured.

## Recommendations & Caveats
- **Confidence gating:** High-confidence errors (`>= 0.80`) fell from `17/37` to `15/38` (`mean_err_conf=0.7402`), but ~39% of remaining errors still occur at `>= 0.80` confidence; consider temperature scaling or an abstention threshold in user-facing apps.
- **Promotion decision:** Recommend promoting the hardened recipe for general field/mobile deployments where robustness matters (`+8.81 pp` at `noise=0.20`, `+1.57 pp` mean corrupted accuracy, `+6.61 pp` worst-case floor) for a `-0.31 pp` (1-image) clean cost, provided overexposure (`brightness >= 1.5x`) is rare or addressed via follow-up augmentation/white-balance normalization. Keep `project/` artifacts untouched as the Labs 01–10 reproducible baseline.

## Ethical Considerations

- **Academic scope only (no high-stakes decisions):** Both the Fashion-MNIST classifier and the UCI Adult income model are coursework benchmarks, not certified systems for employment, lending, medical, or safety-critical decisions.
- **Fairness & historical bias:** UCI Adult reflects 1994 U.S. Census socioeconomic disparities; removing `sex` and `race` fails to remove proxy bias, and single-metric reweighting trades demographic parity against equalized odds (`sex` DP dropped `0.1782 -> 0.0892`, while `sex` EO rose `0.0877 -> 0.1273`). Small groups (`Amer-Indian-Eskimo` `n=129`, `Other` `n=134`) require cautious interpretation.
- **Security & misuse awareness:** FGSM evaluation shows standard CNNs are fragile under small imperceptible perturbations (`0.9241 -> 0.1678` at `eps=0.10`), so untrusted public deployments require input validation, rate limiting, and monitoring rather than relying on clean accuracy alone.
- **Privacy & cultural representation:** No personally identifiable user photos should be stored without consent in the dish classifier demo; cultural food predictions should communicate confidence and avoid presenting guesses over unfamiliar or mixed dishes as authoritative.
