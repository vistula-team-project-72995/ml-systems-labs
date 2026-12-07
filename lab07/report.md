# Lab 7: Compression: pruning and distillation

## 1. Goal
Train an oversized CNN on Fashion-MNIST (about 1M parameters), compress it with magnitude pruning (unstructured global and
layer-wise, and structured filter removal) and with knowledge distillation into a student of about 100k parameters, and
compare all models on accuracy, size, latency, compute and energy. The main question is which compression methods
change what the hardware actually does (latency, energy) and which only change how the weights are stored.

## 2. Method
- **Data and baseline** (`src/train_baseline.py`): Fashion-MNIST, 55,000 train / 5,000 validation / 10,000 test images
  (seed 42). The baseline CNN has three 3x3 conv layers (32, 64, 128 filters, each with ReLU and max-pooling) and two fully
  connected layers (768 hidden units, dropout 0.3): 985,866 parameters. Training: SGD with momentum 0.9, learning rate 0.05
  with cosine decay, weight decay 5e-4, batch 128, 10 epochs, no data augmentation.
- **Unstructured pruning** (`src/prune_experiments.py`): all conv and fully connected weights are ranked by absolute value
  and the smallest ones are masked, at sparsity 0, 0.25, 0.5, 0.75, 0.9 and 0.95. Global: one threshold for all layers.
  Layer-wise: every layer is pruned to the same sparsity. Fine-tuning: 3 epochs, learning rate 0.01 with cosine decay, with
  the mask fixed (masked gradients and weights); the script checks that the pruned weights stay exactly zero.
- **Structured pruning**: in every conv layer the filters with the smallest L2 norm are removed (10%, 25%, 50%), and a
  physically narrower network is built (the matching input channels of the next layer and the matching columns of the first
  fully connected layer are removed too). A check confirms that the narrower network gives the same outputs as the original
  with those filters set to zero (maximum difference 0). Then 3 epochs of fine-tuning as above.
- **Latency and size** (`src/latency_size.py`, `src/student_latency_check.py`): PyTorch eager mode on the CPU, 1 thread.
  Single image: 20 warm-up calls, then 300 timed calls (the manual asks for at least 100), median reported. Batch 128: 30 timed
  calls, median. The baseline is measured again at the end as a control for drift. Size: the dense float32 state dict file
  written by `torch.save`, the same file gzip-compressed, and a CSR sparse format (values, int32 column indices and row pointers
  of every weight tensor). For a sparse run, the two fully connected layers were also executed with PyTorch's CSR matrix
  multiplication (the convolutions have no sparse kernel and stay dense).
- **Distillation** (`src/distill.py`): teacher = the baseline, student = 98,442 parameters (16, 32, 64 filters, 128 hidden units).
  Loss = 0.5 * cross-entropy + 0.5 * T^2 * KL with T = 4. The standard direction is KL(teacher || student); because the manual
  writes the arguments in the other order I also trained the literal reverse KL(student || teacher). Each of the three variants
  (plain, distillation, reverse distillation) was trained with 3 seeds (42, 43, 44), 10 epochs, same recipe as the baseline.
  A first attempt without learning-rate warm-up made most distilled students collapse to chance accuracy (the teacher is very
  confident, so the first full-size steps destroyed the student); the plain student survived. The final runs use a 200-step linear
  warm-up for all three variants, so the comparison stays fair.
- **Energy** is not measured: macOS offers no simple energy counter, so I estimate energy per inference as the measured latency
  times an assumed 5 W of CPU power. This number therefore only restates the latency; I also report training time.
- Machine: MacBook Pro, Apple M1 Pro, 16 GB RAM, 8 CPU cores, CPU only (no GPU), macOS, on AC power. Python 3.11.8, torch 2.14.1, numpy 2.4.6, scipy 1.17.1 (full list in `results/versions.txt`).
  Seeds fixed to 42 (and 43, 44 for the student comparison).

## 3. Results

### 3.1 Oversized baseline (task 1)
| metric | value |
|---|---|
| parameters | 985,866 |
| multiply-accumulates per image | 8.34 M |
| test accuracy (validation) | 92.41% (92.34%) |
| dense size on disk | 3.95 MB |
| single-image latency, batch 128 latency | 0.309 ms, 43.8 ms |
| training time | 259 s |

Training curve: `results/baseline_training.png`.

### 3.2 Magnitude pruning and sparsity curves (task 2)
Test accuracy, right after pruning and after 3 epochs of fine-tuning (baseline: 92.41%).

| sparsity | global, no fine-tuning | global, fine-tuned | layer-wise, no fine-tuning | layer-wise, fine-tuned |
|---|---|---|---|---|
| 0 | 92.41% | 92.24% | 92.41% | 92.24% |
| 0.25 | 92.44% | 92.25% | 92.17% | 92.33% |
| 0.5 | 92.39% | 92.36% | 91.33% | 92.25% |
| 0.75 | 92.38% | 92.26% | 67.68% | 92.00% |
| 0.9 | 91.87% | 92.16% | 22.12% | 90.66% |
| 0.95 | 90.23% | 91.84% | 18.10% | 89.01% |

Structured pruning (whole filters, physically removed):

| filters removed | channels | parameters | weights removed | no fine-tuning | fine-tuned |
|---|---|---|---|---|---|
| 10% | 29-58-115 | 878,969 | 10.9% | 91.47% | 92.41% |
| 25% | 24-48-96 | 724,234 | 26.6% | 91.72% | 92.28% |
| 50% | 16-32-64 | 474,122 | 52.0% | 86.53% | 91.90% |

Plot of accuracy against sparsity for all three methods: `results/sparsity_curves.png`.

### 3.3 Latency and size (task 3)
Single-image latency with 1 thread (median of 300 calls) and batch-128 latency. Speed-up is relative to the baseline.

| model | non-zero params | latency batch 1 (ms) | speed-up | latency batch 128 (ms) | speed-up | test acc |
|---|---|---|---|---|---|---|
| baseline (dense) | 985,866 | 0.309 | 1.00x | 43.8 | 1.00x | 92.41% |
| global 90%, dense kernels | 99,489 | 0.306 | 1.01x | 45.4 | 0.97x | 92.16% |
| global 95%, dense kernels | 50,246 | 0.307 | 1.01x | 45.6 | 0.96x | 91.84% |
| layer-wise 90%, dense kernels | 99,490 | 0.307 | 1.01x | 45.5 | 0.96x | 90.66% |
| layer-wise 95%, dense kernels | 50,247 | 0.307 | 1.01x | 45.4 | 0.96x | 89.01% |
| global 90% + CSR sparse FC layers | 99,489 | 0.774 | 0.40x | 46.6 | 0.94x | 92.16% |
| global 95% + CSR sparse FC layers | 50,246 | 0.635 | 0.49x | 45.8 | 0.96x | 91.84% |
| layer-wise 95% + CSR sparse FC layers | 50,247 | 0.642 | 0.48x | 46.0 | 0.95x | 89.01% |
| structured 10% filters | 878,969 | 0.301 | 1.03x | 37.2 | 1.18x | 92.41% |
| structured 25% filters | 724,234 | 0.244 | 1.27x | 30.1 | 1.46x | 92.28% |
| structured 50% filters | 474,122 | 0.181 | 1.71x | 18.7 | 2.34x | 91.90% |
| student, plain (98k) | 98,442 | 0.166 (see below) | 1.94x | 18.4 | 2.38x | 91.82% (seed 42) |
| student, distilled (98k) | 98,442 | 0.166 (see below) | 1.94x | 18.5 | 2.37x | 92.15% (seed 42) |
| baseline, measured again at the end (control) | 985,866 | 0.306 | 0.99x | 45.7 | 0.96x | 92.41% |

The control row shows how large the measurement noise is: the same dense baseline gave 0.309 and 0.306 ms for a single image
and 43.8 and 45.7 ms for batch 128, so differences of a few percent are not real.

Check of the student latency. In one measurement the two students, which have the identical architecture, gave 0.165 and 0.257 ms
for a single image (and in an earlier run the order was swapped), while batch 128 agreed (18.4 and 18.5 ms). I therefore measured
the baseline, both trained students and a student with random weights 5 times each, with fresh loads and alternating order:

| model | median (ms) | min | max |
|---|---|---|---|
| baseline | 0.3211 | 0.3070 | 0.3225 |
| student, plain | 0.1653 | 0.1647 | 0.1661 |
| student, distilled | 0.1672 | 0.1653 | 0.1783 |
| student, random weights | 0.1647 | 0.1645 | 0.1866 |

The 0.257 ms was a measurement artefact; all 15 student measurements lie between 0.1645 and 0.1866 ms (median 0.1658 ms),
so the table uses 0.166 ms for both students (1.94x faster than the baseline measured in the same session).

On-disk size:

| model | dense file (MB) | dense, gzip (MB) | CSR sparse format (MB) |
|---|---|---|---|
| baseline | 3.95 | 3.66 | 7.89 |
| global 90% | 3.95 | 0.72 | 0.80 |
| global 95% | 3.95 | 0.49 | 0.41 |
| layer-wise 90% / 95% | 3.95 | 0.74 / 0.53 | 0.80 / 0.41 |
| structured 10% / 25% / 50% | 3.52 / 2.90 / 1.90 | 3.26 / 2.69 / 1.76 | 7.04 / 5.80 / 3.80 |
| student (98k) | 0.40 | 0.37 | 0.79 |

One layer in isolation (first fully connected layer, 1152 x 768, one thread), dense matrix multiplication against CSR sparse
multiplication at the same sparsity:

| sparsity | batch 1: dense (us) | batch 1: CSR (us) | batch 128: dense (us) | batch 128: CSR (us) |
|---|---|---|---|---|
| 0 | 23.4 | 6892 | 297.7 | 15133 |
| 0.5 | 23.2 | 3438 | 221.2 | 8429 |
| 0.9 | 23.1 | 696 | 289.1 | 1788 |
| 0.95 | 23.1 | 354 | 287.1 | 994 |
| 0.99 | 23.1 | 80.5 | 281.2 | 291 |

Plots: `results/latency_size.png`.

### 3.4 Distillation (task 4)
Test accuracy of the three student variants (98,442 parameters) for each seed, T = 4, alpha = 0.5:

| variant | seed 42 | seed 43 | seed 44 | mean | std |
|---|---|---|---|---|---|
| plain (no teacher) | 91.82% | 91.32% | 91.85% | 91.66% | 0.30 |
| distilled, KL(teacher \|\| student) | 92.15% | 92.12% | 91.99% | 92.09% | 0.09 |
| distilled, KL(student \|\| teacher) (literal manual) | 91.92% | 92.02% | 92.23% | 92.06% | 0.16 |
| teacher (baseline, 985,866 parameters) | 92.41% | | | | |

| | teacher | plain student | distilled student |
|---|---|---|---|
| parameters | 985,866 | 98,442 | 98,442 |
| dense size (MB) | 3.95 | 0.40 | 0.40 |
| latency batch 1 (ms) | 0.309 | 0.166 | 0.166 |
| latency batch 128 (ms) | 43.8 | 18.4 | 18.5 |

Plot: `results/distillation.png`.

### 3.5 Summary by efficiency pillar (task 5)
| model | DATA: passes over 55k images / supervision | MODEL: parameters (non-zero), test accuracy | MODEL: size dense / CSR (MB) | COMPUTE: MACs dense / non-zero (M), latency batch 1 | ENERGY: est. per inference (uJ, 5 W assumed), training time |
|---|---|---|---|---|---|
| Baseline (teacher) | 10 / hard labels | 985,866 (985,866), 92.41% | 3.95 / 7.89 | 8.34 / 8.34, 0.309 ms (1.00x) | 1547, 259 s |
| Global pruning 90%, dense kernels | 13 / hard labels | 985,866 (99,489), 92.16% | 3.95 / 0.80 | 8.34 / 3.67, 0.306 ms (1.01x) | 1531, 336 s |
| Global pruning 90% + CSR FC | 13 / hard labels | 985,866 (99,489), 92.16% | 3.95 / 0.80 | 8.34 / 3.67, 0.774 ms (0.40x) | 3872, 336 s |
| Structured pruning 50% | 13 / hard labels | 474,122 (474,122), 91.90% | 1.90 / 3.80 | 2.37 / 2.37, 0.181 ms (1.71x) | 903, 310 s |
| Student, plain | 10 / hard labels | 98,442 (98,442), 91.66% (mean of 3) | 0.40 / 0.79 | 1.99 / 1.99, 0.166 ms (1.94x) | 829, 165 s |
| Student, distilled | 10 / hard labels + teacher soft labels (needs the trained teacher) | 98,442 (98,442), 92.09% (mean of 3) | 0.40 / 0.79 | 1.99 / 1.99, 0.166 ms (1.94x) | 829, 165 s (+259 s for the teacher) |

The training time of the pruned models includes the 259 s of the baseline plus the fine-tuning; the distilled student also
needs the teacher, so its full pipeline costs 259 + 165 s.

### 3.6 Limitations
The pruning and structured-pruning results come from one seed, and the plain student alone varies by 0.30 percentage points
between seeds (and a dense fine-tuned model differs from the original by 0.17 points), so accuracy differences of about 0.3
points or less are not meaningful. Three seeds are too few for a formal significance test of distillation. All latency numbers are
for PyTorch eager mode on one Mac, with 1 thread; the slow sparse results describe PyTorch's CSR kernel on this CPU and not every
sparse library or hardware. Energy is an assumption-based estimate. Early latency runs showed differences of 15 to 20 percent
between identical computations, which is why the final script uses 300 calls, a control row and a repeated student check.

## 4. Conclusions
1. **Which weights you prune matters more than how many, and fine-tuning repairs a lot.** Global magnitude pruning kept the
   accuracy almost unchanged up to 90 to 95 percent sparsity (92.16% and 91.84% against 92.41%), while pruning every layer by the
   same amount lost much more (90.66% and 89.01%), and right after pruning it collapsed to 22% and 18% before fine-tuning brought it
   back. The reason is how the weights are distributed: the first fully connected layer holds about 90% of all weights and is very
   redundant, whereas the first convolution has only 288 weights, so a uniform 95% cut leaves it almost empty. A global threshold
   removes weights mostly from the big redundant layer. Removing 50% of the conv filters cost 0.5 points (91.90%) after fine-tuning,
   which is a little worse than unstructured pruning at the same sparsity (92.36% global), because whole filters are coarser than
   single weights, but fine-tuning recovered it from 86.53%.
2. **Fewer weights is not the same as faster, and only structured pruning changed the speed.** The dense models with 90% or 95% zeros
   ran at 1.01x the baseline speed for one image and at 0.96x for batch 128, which is within the measurement noise, because
   dense convolution and matrix-multiplication kernels do the same multiplications whether a weight is zero or not, and skipping
   zeros inside a vectorised kernel would cost more than it saves. The dense file is also exactly as large (3.95 MB). The savings
   appear only in a sparse or compressed format: the CSR file is 0.80 MB at 90% and 0.41 MB at 95% sparsity (about 5x and 10x smaller),
   and gzip gets 0.72 and 0.49 MB, but CSR is larger than the dense file when sparsity is below about 50% because each value
   also needs an index (7.89 MB for the baseline). Running the layers with a sparse kernel made the model slower (0.4x to 0.5x for a
   single image): on this Mac the dense layer needs 23 us for 885k multiplications, while the CSR version needs 80 us even at 99%
   sparsity, and by extrapolation it only breaks even at about 99.7%. Also, 90% of the weights being zero left 44% of the
   multiply-accumulates (3.67 M of 8.34 M), because the convolutions, which dominate the computation, are pruned less than the large
   fully connected layer. Removing whole filters gave real gains, 1.71x for one image and 2.34x for batch 128 with 50% of the
   filters removed, but the 3.5x reduction in multiply-accumulates did not give a 3.5x speed-up, because fixed per-layer overheads
   remain for a single image.
3. **Distillation gave the best accuracy for the cost, but it needs a teacher and the gain is small.** The student with 10 times fewer
   parameters (0.40 MB instead of 3.95 MB, 4 times fewer multiply-accumulates) is about 1.9x faster for one image and 2.4x faster for
   batch 128. Trained only on the labels it reaches 91.66% on average over three seeds, and with the teacher's soft labels (T = 4,
   alpha = 0.5) 92.09%, which is 0.32 points below the teacher (92.41%). All three distilled seeds were better than all three plain
   seeds and the spread was smaller (0.09 against 0.30 points), but with three seeds I can only call this a consistent small
   gain of about 0.4 points and not a proven one. The direction of the KL term did not matter (92.09% and 92.06%). Distillation was
   also fragile: without a learning-rate warm-up most distilled students collapsed to chance accuracy. Across the pillars, unstructured
   pruning improved the model and data-storage pillars only in a sparse format and left latency and energy unchanged, structured pruning
   and the smaller student reduced compute, latency and the estimated energy per inference (about 903 and 829 uJ against 1547 uJ), and the
   distilled student gave the best result (92.09%, 0.40 MB, 0.166 ms) against structured pruning at 50% (91.90%, 1.90 MB, 0.181 ms), at the price of
   training the teacher first (259 s plus 165 s). For deployment under tight size and latency limits, I would therefore change the
   architecture (a smaller student or removed filters) and use sparsity only to compress the stored file.
