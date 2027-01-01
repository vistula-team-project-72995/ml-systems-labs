# Data Card — Azerbaijani Cuisine Dataset (Coursework Split)

**Student:** Umud Kalbizada (ID: 72995) | **Course:** Machine Learning (`CII5SE039CI`), Group 01

## 1. Source & Licensing
- **Primary dataset:** [`ARMammadli/azerbaijani-cuisine`](https://huggingface.co/datasets/ARMammadli/azerbaijani-cuisine) (A. R. Mammadli, ADA University `CSCI4701`), MIT license.
- **Pretraining data:** `ImageNet-1K` via `torchvision` (`ResNet50_Weights.IMAGENET1K_V2`, `MobileNet_V2_Weights.IMAGENET1K_V1`).
- **Copyright caveat:** Images were scraped from websites and some carry watermarks, so original photo copyrights are unverified. Raw images and thumbnails (`data/`, `results/sample_grid.png`) are **gitignored**.

## 2. Dataset Statistics & Deduplication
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

### Removed Near-Duplicate Pairs (`pHash d ≤ 6`)
| Removed Path | Kept Path | Hamming `d` | Class | Crossed Split? |
|---|---|---:|---|---|
| `azerbaijani-cuisine/train/Dolma/Dolma_063.jpg` | `azerbaijani-cuisine/test/Dolma/Dolma_008.jpg` | 6 | dolma | yes |
| `azerbaijani-cuisine/train/Dolma/Dolma_070.jpg` | `azerbaijani-cuisine/test/Dolma/Dolma_009.jpg` | 4 | dolma | yes |
| `azerbaijani-cuisine/train/Dolma/Dolma_022.jpg` | `azerbaijani-cuisine/train/Dolma/Dolma_018.jpg` | 4 | dolma | no |
| `azerbaijani-cuisine/valid/Pakhlava/Pakhlava_001.jpg` | `azerbaijani-cuisine/train/Pakhlava/Pakhlava_017.jpg` | 6 | pakhlava | yes |
| `azerbaijani-cuisine/train/Plov/Plov_033.jpg` | `azerbaijani-cuisine/train/Plov/Plov_031.jpg` | 6 | plov | no |
| `azerbaijani-cuisine/valid/Soups/Soups_007.jpg` | `azerbaijani-cuisine/train/Soups/Soups_059.jpg` | 6 | soups | yes |

## 3. Evaluation Split (`splits/splits.json`)
Merged after deduplication and split with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`63–64` images/fold; 1 image ≈ `1.56–1.59 pp`).

| Fold | dolma | kebabs | pakhlava | plov | soups | Total |
|---|---|---|---|---|---|---|
| `fold_0` | 23 | 10 | 6 | 9 | 16 | 64 |
| `fold_1` | 23 | 10 | 6 | 9 | 16 | 64 |
| `fold_2` | 23 | 10 | 6 | 9 | 16 | 64 |
| `fold_3` | 23 | 9 | 6 | 9 | 16 | 63 |
| `fold_4` | 23 | 9 | 6 | 9 | 16 | 63 |

## 4. Preprocessing & Limitations
- Pretrained backbones use ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- Linear probe `StandardScaler` and INT8 calibration (`64` stratified images/fold) fit strictly inside each fold's training split.
- **Limitations:** Small sample size (`n=318`, only `6` `pakhlava`/fold); class imbalance (`dolma` 36.2% vs `pakhlava` 9.4%, mitigated via `sqrt` inverse-frequency weights); domain shift vs. handheld phone photos; closed 5-class space (no rejection class). Optional Wikimedia Baku landmarks extension omitted to keep strictly 5 food classes.

### Known Biases

- **Web-sourced presentation bias:** Images collected from public food-photo sources skew toward professionally lit, centered restaurant/editorial plates rather than casual smartphone angles, dim lighting, takeout containers, or partially eaten dishes.
- **Geographic and culinary coverage bias:** Only a fixed set of Azerbaijani dishes is represented; regional home-cooking variations, closely related dishes from neighboring cuisines (Turkish, Persian, Caucasian), and mixed plates/thalis fall outside the label space and trigger overconfident misclassifications.
- **Sample-size and class-imbalance variance:** With `n=318` total deduplicated images across 5 folds, minority classes have small per-fold support, inflating variance in per-class accuracy/F1 and potentially masking rare failure modes.

## 5. Reproducibility
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('ARMammadli/azerbaijani-cuisine', repo_type='dataset', local_dir='project/data/raw')"
python project/src/prepare_data.py
```
