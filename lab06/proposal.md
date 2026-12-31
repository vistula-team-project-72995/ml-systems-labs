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
