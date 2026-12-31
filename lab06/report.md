# Lab 6: Training pipelines and project proposal

## 1. Goal
Restructure the training of my best Lab 3 model (the 2-stage CNN, 49,434 parameters) into a reproducible pipeline driven
by one YAML config with MLflow tracking and checkpoints, then use it to profile an epoch, find the data-loading
bottleneck, study batch size, learning-rate schedules, optimizers and gradient accumulation, and show that an
interrupted run can be resumed exactly. The individual project proposal (task 8) is approved and completed, see 3.9.

## 2. Method
- **Pipeline** (`src/train.py`, `src/pipeline.py`, `configs/base.yaml`): one YAML object sets seed, data, model, optimizer,
  scheduler, accumulation steps, checkpoint folder and MLflow settings. Every run logs its parameters, per-epoch metrics
  (loss, accuracy, learning rate, throughput, time split) and artifacts (config, history, curves, checkpoint) to a local
  MLflow store (`results/mlflow.db`, recreated by `run_all.sh`, not committed). Checkpoints contain model, optimizer, scheduler, history and all random-number and
  data-order states.
- **Data and model**: Fashion-MNIST, 55,000 train / 5,000 validation (held out of the 60,000 training images, seed 42) /
  10,000 test. The test set is only evaluated once at the end of each run. Model: Lab 3 CNN, no BatchNorm.
- **Main run**: SGD with momentum 0.9, learning rate 0.05, batch 128, cosine schedule, 10 epochs, seed 42, CPU.
- **Profiling** (`src/profile_epoch.py`): one epoch with `torch.profiler`, with the data loading, forward, backward and
  optimizer step labelled, plus plain wall-clock timers of a separate un-profiled epoch as a cross-check. 0 workers.
- **Studies** (`src/study_*.py`): every setting runs in its own process, so peak memory (peak resident set size of the
  process, RSS) is measured per run. Workers: 1 warm-up epoch + 5 timed epochs, median. Batch size: 5 epochs, fixed
  learning rate 0.05, constant. Schedulers: StepLR (step 3, gamma 0.5), CosineAnnealingLR, ReduceLROnPlateau (factor 0.5,
  patience 1, on validation loss) with SGD+momentum (lr 0.05) and Adam (lr 0.001), 10 epochs each. Accumulation: 5
  epochs, same learning rate. Resume: 6 epochs, interrupted after epoch 3.
- Machine: MacBook Pro, Apple M1 Pro, 16 GB RAM, 8 CPU cores, CPU only (no GPU), macOS, on AC power. Python 3.11.8, torch 2.14.1, torchvision 0.29.1, numpy 2.4.6, mlflow 3.18.0,
  PyYAML 6.0.1 (full list in `results/versions.txt`). Seed 42 everywhere.

## 3. Results

### 3.1 Main pipeline run (task 1)
| setting | value |
|---|---|
| epochs / batch / optimizer / scheduler | 10 / 128 / SGD momentum 0.9, lr 0.05 / cosine |
| final train loss, train accuracy | 0.1903, 93.09% |
| final validation accuracy | 91.52% |
| test accuracy | 91.40% |
| median throughput, time per epoch | 2934 samples/s, about 18.7 s |
| peak RSS | 977 MB |

Curves: `results/checkpoints/base/curves.png` is not committed; the same curves are stored as an artifact of the MLflow run `base`.

### 3.2 Profile of one epoch (task 2, batch 128, 0 workers)
| phase | torch.profiler (ms) | profiler share | wall-clock (ms) | wall-clock share |
|---|---|---|---|---|
| data loading | 3437.5 | 18.8% | 2682.8 | 15.1% |
| forward | 4613.9 | 25.2% | 4648.0 | 26.2% |
| backward | 10095.9 | 55.2% | 10230.7 | 57.7% |
| optimizer step | 144.6 | 0.8% | 164.0 | 0.9% |

Plot: `results/profile_breakdown.png`; top operators: `results/profile_top_ops.txt`.

### 3.3 DataLoader workers (task 3, median of 5 timed epochs after 1 warm-up)
| num_workers | epoch time (s) | throughput (samples/s) | waiting for data (s) | waiting share |
|---|---|---|---|---|
| 0 | 17.89 | 3069 | 2.722 | 15.2% |
| 1 | 15.81 | 3472 | 0.149 | 0.9% |
| 2 | 15.56 | 3529 | 0.151 | 1.0% |
| 4 | 15.88 | 3457 | 0.152 | 1.0% |
| 8 | 15.46 | 3552 | 0.152 | 1.0% |

Plot: `results/workers_study.png`.

### 3.4 Batch size (task 4, 5 epochs, learning rate fixed at 0.05)
| batch size | steps per epoch | throughput (samples/s) | peak RSS (MB) | final train loss | final val acc | test acc |
|---|---|---|---|---|---|---|
| 32 | 1718 | 2641 | 804.9 | 0.2612 | 88.56% | 88.54% |
| 64 | 859 | 3046 | 857.0 | 0.2523 | 90.04% | 90.13% |
| 128 | 429 | 3412 | 951.3 | 0.2663 | 89.48% | 89.85% |
| 256 | 214 | 3889 | 1003.9 | 0.3050 | 88.42% | 88.94% |
| 512 | 107 | 3925 | 1022.4 | 0.3586 | 86.46% | 86.53% |

Plot: `results/batch_size_study.png`.

### 3.5 Learning-rate schedules and optimizers (task 5, 10 epochs each)
| optimizer | scheduler | best val acc | final val acc | final train loss | lr in last epoch | test acc |
|---|---|---|---|---|---|---|
| SGD + momentum | StepLR | 91.30% | 91.18% | 0.1994 | 6.25e-03 | 91.13% |
| SGD + momentum | CosineAnnealingLR | 91.52% | 91.52% | 0.1903 | 1.22e-03 | 91.40% |
| SGD + momentum | ReduceLROnPlateau | 91.08% | 91.08% | 0.2116 | 5.00e-02 | 90.84% |
| Adam | StepLR | 88.18% | 88.18% | 0.2955 | 1.25e-04 | 88.40% |
| Adam | CosineAnnealingLR | 88.36% | 88.36% | 0.2888 | 2.45e-05 | 88.56% |
| Adam | ReduceLROnPlateau | 89.30% | 89.30% | 0.2694 | 1.00e-03 | 89.03% |

Plot: `results/scheduler_study.png`.

### 3.6 Gradient accumulation (task 6)
Exact check on one batch of 256 random samples: the largest absolute difference between the gradient of one batch of
256 and the sum of 4 accumulated micro-batches of 64 (each loss divided by 4) is 3.87e-08.

| setting | effective batch | optimizer steps per epoch | final train loss | final val acc | test acc | median epoch time (s) |
|---|---|---|---|---|---|---|
| batch 256, no accumulation | 256 | 214 | 0.3050 | 88.42% | 88.94% | 13.96 |
| batch 64, accumulation 4 | 256 | 214 | 0.3025 | 88.32% | 88.59% | 17.64 |
| batch 64, no accumulation (reference) | 64 | 859 | 0.2523 | 90.04% | 90.13% | 18.23 |

The largest difference between the two effective-batch-256 runs over all 5 epochs is 0.0025 in training loss and
0.22 percentage points in validation accuracy. Plot: `results/accumulation_study.png`.

### 3.7 Interrupt and resume (task 7, 6 epochs, interrupted after epoch 3)
| epoch | phase | train loss, uninterrupted | train loss, resumed | val acc, uninterrupted | val acc, resumed | abs. loss difference |
|---|---|---|---|---|---|---|
| 1 | before interruption | 0.67641 | 0.67641 | 82.34% | 82.34% | 0 |
| 2 | before interruption | 0.385306 | 0.385306 | 84.68% | 84.68% | 0 |
| 3 | before interruption | 0.313431 | 0.313431 | 87.82% | 87.82% | 0 |
| 4 | after resume | 0.27576 | 0.27576 | 89.02% | 89.02% | 0 |
| 5 | after resume | 0.247571 | 0.247571 | 90.22% | 90.22% | 0 |
| 6 | after resume | 0.229725 | 0.229725 | 90.36% | 90.36% | 0 |

Plot: `results/resume_study.png`.

### 3.8 MLflow runs
All 23 runs (main run, profiling, 5 worker settings, 5 batch sizes, 6 scheduler/optimizer runs, 3 accumulation runs and
the 2 resume runs) were tracked in a local MLflow store (SQLite) and exported to `results/mlflow_runs.csv`; the database file itself is not committed because it is a machine-specific binary, and `run_all.sh` recreates it. The interrupted and
resumed run is one MLflow run whose curves continue after the resume. The final checkpoint of the main run is stored as
an MLflow artifact in `results/mlartifacts`.

Screenshot of the MLflow UI with all runs: `results/mlflow_ui.png`.

### 3.9 Individual project proposal (task 8)
Approved and completed. The custom dataset `ARMammadli/azerbaijani-cuisine` (A. R. Mammadli, ADA University `CSCI4701`, MIT license) was approved for the individual project: `324` raw images deduplicated via pHash to `318` samples across 5 classes (`dolma`, `soups`, `kebabs`, `plov`, `pakhlava`). Source, licensing, dataset size, class imbalance (`dolma` 36.2% vs `pakhlava` 9.4%), and known biases/limitations are documented in `../project/data_card.md`, model details in `../project/model_card.md`, and the full report in `../project/report.md`.

### 3.10 Limitations
Every configuration was run once with seed 42, so differences of a few tenths of a percentage point (for example batch 64
against batch 128, or the three SGD schedules) are within what a different seed could change. Peak memory is the peak
resident set size of the whole process on the CPU; it includes about 800 MB of Python and PyTorch overhead, so it
understates how much memory the batch itself needs. Throughput and time numbers come from one Mac running only this job.

## 4. Conclusions
1. **The CNN is limited by computation, and one data-loading worker is enough.** In the profiled epoch the backward pass took
   55% of the time, the forward pass 25%, the data loading 19% and the optimizer step under 1%. The backward pass costs about
   2.2 times as much as the forward pass, because it computes gradients with respect to both activations and weights. With 0
   workers the training loop waited about 2.7 s per epoch (15%) for data. A single worker reduced that wait to 0.15 s and cut
   the epoch from 17.9 s to 15.8 s (12% faster, throughput 3069 to 3472 samples/s), but 2, 4 and 8 workers gave no further
   gain (15.5 to 15.9 s), since after the first worker the model computation is the bottleneck. More workers would only add
   processes and memory.
2. **Batch size trades speed against the number of updates, and accumulation reproduces a larger batch.** Throughput
   rose from 2641 samples/s at batch 32 to 3889 at batch 256 and then flattened (3925 at 512), while peak memory grew only
   from 805 to 1022 MB because the small CNN's activations are tiny next to the PyTorch runtime itself. With a fixed learning
   rate and 5 epochs, accuracy did not follow throughput: it was best at batch 64 (90.13%) and fell to 86.53% at batch 512,
   where there are only 107 updates per epoch against 859. Gradient accumulation with batch 64 and 4 steps produced a
   gradient that matched the batch of 256 to 3.9e-08, and its training curves stayed within 0.0025 loss of the real
   batch-256 run, so it gives the same learning behaviour with the memory of a small batch. The price was time: 17.6 s
   per epoch against 14.0 s (26% slower), because small batches use the CPU less efficiently.
3. **SGD with cosine decay worked best here, and a checkpoint can resume a run exactly.** With the same 10-epoch budget
   SGD with momentum reached 90.8 to 91.4% test accuracy, and Adam only 88.4 to 89.0%. The best SGD run used cosine
   annealing (91.40%), which brings the learning rate close to zero at the end. ReduceLROnPlateau never reduced the
   learning rate in 10 epochs because the validation loss kept improving, so it acted like a constant learning rate. Adam
   did best with that constant 0.001 (89.03%) and worse when step and cosine decay shrank its rate to 1e-4 or less, which
   suggests it was under-trained in this short budget; I did not tune Adam's learning rate, so this comparison says
   little about Adam in general. For reproducibility, the run interrupted after epoch 3 and resumed gave exactly the same
   training loss and validation accuracy as the uninterrupted run at every epoch (difference 0), because the checkpoint
   stores not only the weights but also the optimizer momentum, scheduler state and the random generators that fix the
   data order.
