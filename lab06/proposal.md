# Individual Project Proposal: compact on-device clothing classifier

**Student:** Umud Kalbizada  **Student ID:** 72995  **Course:** Machine Learning Systems (Lab 6)  **Status:** archived initial Fashion-MNIST draft (superseded by the approved `ARMammadli/azerbaijani-cuisine` project in `../project/report.md` and `../project/data_card.md`)

## 1. Problem
Retail and wardrobe apps need to recognise garment categories (shirt, sneaker, bag, ...) directly on the phone, for
offline photo tagging and search. Accurate CNNs are too large for this, so the problem is: *how small and fast can a
classifier become while keeping most of the accuracy of a large model?* The project studies this trade-off end to end,
from training to a measured deployment budget.

## 2. Dataset
**Fashion-MNIST** (Zalando Research), the default project dataset: 60,000 training and 10,000 test images, 28x28
grayscale, 10 classes, about 30 MB, MIT license. I use a fixed split of 55,000 train / 5,000 validation / 10,000 test
(seed 42). Known biases and limits, to be documented in `data_card.md`: only 10 garment categories, centred studio
product photos on plain backgrounds, low resolution, and frequent confusion between visually similar classes (shirt,
T-shirt, pullover, coat), so results will not transfer directly to real phone photos.

## 3. Success metric
- **Primary:** top-1 test accuracy >= 93.0% for the final deployable model, with macro-F1 and the per-class confusion matrix reported.
- **Compression quality:** the final model loses at most 1.5 percentage points against the large teacher model.
- **Ablation:** show the effect of each optimisation step (student without teacher, with distillation, with quantization).

## 4. Deployment constraints
- Single-sample inference latency **<= 50 ms** (batch 1, CPU, median of 100 runs after warm-up).
- Serialized model size **<= 5 MB**.
- Runs on a CPU without GPU or special hardware.

## 5. Planned optimization
1. **Knowledge distillation** (main technique): a ResNet-style teacher (about 11M parameters, roughly 45 MB, far over the size budget) transfers its soft predictions to a compact student of at most 1M parameters (about 4 MB). The Lab 3 CNN trained in Lab 6 is the baseline architecture family and the no-teacher reference. Temperature and loss weight are tuned on the validation set.
2. **Post-training INT8 quantization** of the student, to gain size and latency margin (expected about 4x smaller).
3. Pruning is left as an optional extension if time allows.

## 6. Plan
1. Train teacher and baseline student with the Lab 6 YAML + MLflow pipeline.
2. Distillation experiments (temperature, alpha), compare with the no-teacher student.
3. Quantize the best student; measure accuracy, size and latency against the budgets.
4. Write `data_card.md`, `model_card.md` and the final report.

**Main risk:** on an easy dataset the distillation gain may be small; the ablation will report this honestly either way.

---

## Addendum: Approved Custom Project Dataset (Azerbaijani Cuisine)

Final individual project moved from the archived Fashion-MNIST proposal above to the Azerbaijani cuisine classifier (`project/data_card.md`).

### 1. Source & Licensing
- **Primary dataset:** [`ARMammadli/azerbaijani-cuisine`](https://huggingface.co/datasets/ARMammadli/azerbaijani-cuisine) (A. R. Mammadli, ADA University `CSCI4701`), MIT license.
- **Pretraining data:** `ImageNet-1K` via `torchvision` (`ResNet50_Weights.IMAGENET1K_V2`, `MobileNet_V2_Weights.IMAGENET1K_V1`).
- **Copyright caveat:** Images were scraped from websites and some carry watermarks, so original photo copyrights are unverified. Raw images and thumbnails (`data/`, `results/sample_grid.png`) are **gitignored**.

### 2. Dataset Statistics & Deduplication
- **Raw files:** `324` valid `640×640` RGB JPEGs (`18.9 MB`); original splits: `train=257`, `valid=34`, `test=33`.
- **Deduplication:** Exact SHA-256 **or** 64-bit DCT perceptual hash (`d ≤ 6`), keeping highest-resolution image.
- **Result:** `324 → 318` images (`6` near-duplicates removed; `0` exact SHA-256; `0` cross-class collisions).
- **Cross-split leakage caught:** `4` of `6` removed pairs crossed original splits (`2` `test`↔`train` Dolma, `1` `valid`↔`train` Pakhlava, `1` `valid`↔`train` Soups).

| Class | Raw | Deduplicated | Removed | Share |
|---|---:|---:|---:|---:|
| dolma | 118 | 115 | 3 | 36.2% |
| kebabs | 48 | 48 | 0 | 15.1% |
| pakhlava | 31 | 30 | 1 | 9.4% |
| plov | 46 | 45 | 1 | 14.2% |
| soups | 81 | 80 | 1 | 25.2% |

#### Removed Near-Duplicate Pairs (`pHash d ≤ 6`)
| Removed Path | Kept Path | Hamming `d` | Class | Crossed Split? |
|---|---|---:|---|---|
| `azerbaijani-cuisine/train/Dolma/Dolma_063.jpg` | `azerbaijani-cuisine/test/Dolma/Dolma_008.jpg` | 6 | dolma | yes |
| `azerbaijani-cuisine/train/Dolma/Dolma_070.jpg` | `azerbaijani-cuisine/test/Dolma/Dolma_009.jpg` | 4 | dolma | yes |
| `azerbaijani-cuisine/train/Dolma/Dolma_022.jpg` | `azerbaijani-cuisine/train/Dolma/Dolma_018.jpg` | 4 | dolma | no |
| `azerbaijani-cuisine/valid/Pakhlava/Pakhlava_001.jpg` | `azerbaijani-cuisine/train/Pakhlava/Pakhlava_017.jpg` | 6 | pakhlava | yes |
| `azerbaijani-cuisine/train/Plov/Plov_033.jpg` | `azerbaijani-cuisine/train/Plov/Plov_031.jpg` | 6 | plov | no |
| `azerbaijani-cuisine/valid/Soups/Soups_007.jpg` | `azerbaijani-cuisine/train/Soups/Soups_059.jpg` | 6 | soups | yes |

### Known Biases

- **Web-sourced presentation bias:** Centered, well-lit restaurant imagery overrepresents ideal capture conditions.
- **Culinary coverage bias:** Neighboring cuisines and mixed plates are out-of-distribution.
- **Small-sample variance:** `n=318` deduplicated images across 5 folds leaves small minority-class support.

**Deployment constraints retained:** CPU latency `<= 50 ms`, serialized model size `<= 5 MB` (INT8 MobileNetV2 student distilled from ResNet-50).
