# Lab 8: Quantization and export

## 1. Goal
Quantize weights by hand to see how bit width and scaling granularity change the error, apply PyTorch's post-training dynamic
and static quantization to the models of Lab 7 (baseline, structured-pruned, distilled student), export the models to ONNX and
verify them in ONNX Runtime, and choose a deployment variant for Cloud, Edge, Mobile and TinyML from accuracy, size and latency.

## 2. Method
- **Models** (all from Lab 7, Fashion-MNIST, 10,000 test images): baseline CNN (985,866 parameters, 92.41%), the 50% structured-pruned
  baseline (474,122 parameters, 91.90%) and the distilled student (98,442 parameters, 92.15%, seed 42).
- **Manual quantization** (`src/manual_quant.py`): symmetric, zero-point 0, scale = max(|W|) / (2^(bits-1) - 1) (127 for int8, 7 for
  4-bit, 1 for 2-bit), q = clamp(round(W / scale)), reconstruction = q * scale. Per-tensor: one scale for the tensor. Per-channel: one
  scale per output filter or row. The tensor `conv3.weight` (128 x 64 x 3 x 3 = 73,728 weights) was analysed in detail, the other four
  weight tensors in a second table, and the effect on accuracy was measured by replacing all weights with their reconstructions
  (weights only, activations stay float).
- **PyTorch quantization** (`src/quantize_models.py`): eager mode `torch.ao.quantization` with backend **qnnpack** (Apple Silicon).
  Dynamic: int8 weights of the linear layers, activations quantized at run time (PyTorch has no dynamic quantization for convolutions, so
  the conv layers stay float32). Static: conv+ReLU and linear+ReLU fused, observers inserted, calibrated with **500 random training
  images** (seed 42, from the training split only), then converted to int8 weights and activations. The network was rewritten with
  quantization stubs and checked to give the same outputs as the original in float. `torch.ao.quantization` is deprecated in recent
  PyTorch (it still works in 2.14.1, the version used here), so the deprecation warnings are suppressed.
- **ONNX** (`src/onnx_export.py`): `torch.onnx.export` (TorchScript-based exporter, opset 17, dynamic batch axis), checked with
  `onnx.checker`, then run in ONNX Runtime (CPU provider, 1 thread) and compared with PyTorch on 2,000 test images and with batch 1.
- **Latency** as in Lab 7: PyTorch eager mode or ONNX Runtime, 1 CPU thread, single image = median of 300 timed calls after 20 warm-up
  calls, batch 128 = median of 30 calls. The baseline is measured again at the end as a control. Size = bytes of the saved state dict
  (ONNX: size of the .onnx file).
- Machine: MacBook Pro, Apple M1 Pro, 16 GB RAM, 8 CPU cores, CPU only (no GPU), macOS, on AC power. Python 3.11.8, torch 2.14.1, onnx 1.23.2, onnxruntime 1.32.0, onnxscript 0.7.2 (full list in
  `results/versions.txt`). Seed 42.

## 3. Results

### 3.1 Manual quantization of `conv3.weight` (task 1)
Largest weight magnitude 0.3185. "Step^2/12" is the theoretical error of rounding to a grid with step `scale`.

| bits | scaling | MSE | step^2 / 12 | SQNR (dB) | largest error | weights quantized to 0 | scale range |
|---|---|---|---|---|---|---|---|
| 8 | per-tensor | 5.23e-07 | 5.24e-07 | 33.3 | 1.25e-03 | 3.9% | 2.51e-03 |
| 8 | per-channel | 9.45e-08 | 9.44e-08 | 40.7 | 1.25e-03 | 1.2% | 2.04e-04 to 2.51e-03 |
| 4 | per-tensor | 1.75e-04 | 1.73e-04 | 8.0 | 2.27e-02 | 65.6% | 4.55e-02 |
| 4 | per-channel | 3.12e-05 | 3.11e-05 | 15.5 | 2.27e-02 | 21.7% | 3.70e-03 to 4.55e-02 |
| 2 | per-tensor | 1.08e-03 | 8.45e-03 | 0.13 | 1.59e-01 | 99.8% | 3.18e-01 |
| 2 | per-channel | 8.34e-04 | 1.52e-03 | 1.24 | 1.59e-01 | 89.9% | 2.59e-02 to 3.18e-01 |

Relative MSE (MSE divided by the mean squared weight) of all weight tensors, per-tensor / per-channel:

| tensor | 8-bit | 4-bit | 2-bit |
|---|---|---|---|
| conv1 (32x1x3x3) | 4.3e-05 / 1.4e-05 | 1.4e-02 / 4.2e-03 | 0.64 / 0.22 |
| conv2 (64x32x3x3) | 1.5e-04 / 7.0e-05 | 5.1e-02 / 2.3e-02 | 0.88 / 0.71 |
| conv3 (128x64x3x3) | 4.7e-04 / 8.5e-05 | 0.158 / 0.028 | 0.97 / 0.75 |
| fc1 (768x1152) | 7.0e-04 / 1.1e-04 | 0.263 / 0.035 | 0.99 / 0.78 |
| fc2 (10x768) | 1.4e-04 / 8.4e-05 | 0.042 / 0.028 | 0.86 / 0.67 |

Test accuracy with all five weight tensors replaced by their reconstruction (float32 reference: 92.41%):

| bits | per-tensor | per-channel |
|---|---|---|
| 8 | 92.39% | 92.37% |
| 4 | 91.85% | 92.28% |
| 2 | 11.73% | 39.99% |

Plots (weight histogram, MSE, accuracy): `results/manual_quant.png`.

### 3.2 Dynamic and static quantization (tasks 2 and 3), backend qnnpack
Test accuracy, file size and latency, with the float32 value of the same model for comparison. Speed-up = fp32 time / int8 time.

| model | precision | test acc | size (MB) | latency batch 1 (ms) | speed-up | latency batch 128 (ms) | speed-up |
|---|---|---|---|---|---|---|---|
| baseline | fp32 | 92.41% | 3.947 | 0.302 | 1.00x | 43.0 | 1.00x |
| baseline | dynamic int8 | 92.42% | 1.271 | 0.523 | 0.58x | 45.6 | 0.94x |
| baseline | static int8 | 92.43% | 0.996 | 0.504 | 0.60x | 28.2 | 1.53x |
| pruned 50% | fp32 | 91.90% | 1.900 | 0.179 | 1.00x | 17.6 | 1.00x |
| pruned 50% | dynamic int8 | 91.92% | 0.551 | 0.298 | 0.60x | 18.9 | 0.94x |
| pruned 50% | static int8 | 91.90% | 0.484 | 0.287 | 0.62x | 8.84 | 2.00x |
| distilled student | fp32 | 92.15% | 0.397 | 0.160 | 1.00x | 17.5 | 1.00x |
| distilled student | dynamic int8 | 92.15% | 0.174 | 0.240 | 0.67x | 17.8 | 0.98x |
| distilled student | static int8 | 92.15% | 0.107 | 0.220 | 0.73x | 7.74 | 2.27x |
| baseline fp32, re-measured at the end (control) | fp32 | 92.41% | 3.947 | 0.319 | | 46.7 | |

The control shows the measurement noise: the same model gave 0.302 and 0.319 ms (5.5% apart) and 43.0 and 46.7 ms (8.6% apart), so
differences of about 10% or less are not meaningful.

### 3.3 Calibration experiment (task 3)
Static quantization of the baseline with four different calibration sets. The scales are the activation ranges the observers
recorded (a larger scale means a wider range).

| calibration set | input scale / zero-point | scale after conv1 | scale after conv3 | scale after fc1 | test acc |
|---|---|---|---|---|---|
| 500 random training images (used above) | 0.01110 / 73 | 0.01745 | 0.01778 | 0.01307 | 92.43% |
| 500 images of one class (ankle boot) | 0.01110 / 73 | 0.01675 | 0.01892 | 0.01114 | 92.48% |
| 5 random training images | 0.01110 / 73 | 0.01621 | 0.01874 | 0.00958 | 92.45% |
| 500 images of Gaussian noise | 0.03085 / 127 | 0.01914 | 0.01948 | 0.00845 | 92.36% |

### 3.4 ONNX export and ONNX Runtime (task 4)
| model | ONNX size (MB) | largest logit difference, 2,000 images | difference, batch 1 | same predictions | ONNX Runtime test acc | ORT latency batch 1 (ms) | PyTorch (ms) | ORT latency batch 128 (ms) | PyTorch (ms) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 3.945 | 2.34e-05 | 6.68e-06 | 100% | 92.41% | 0.305 | 0.302 | 32.5 | 29.8 |
| pruned 50% | 1.898 | 2.67e-05 | 3.81e-06 | 100% | 91.90% | 0.114 | 0.175 | 10.8 | 14.9 |
| distilled student | 0.396 | 2.48e-05 | 3.34e-06 | 100% | 92.15% | 0.088 | 0.214 | 9.85 | 15.6 |

All three exports match PyTorch well within the required 1e-4. The PyTorch times in this table were measured in a different
script than those in 3.2 and differ from them by up to 45% (for example the baseline at batch 128: 29.8 against 43.0 ms), so
only the two numbers in the same row of this table should be compared with each other.

### 3.5 Comparison of the variants (task 5)
| variant | precision | backend | parameters | size (MB) | test acc | latency batch 1 (ms) | speed-up | latency batch 128 (ms) | ONNX Runtime fp32, batch 1 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | fp32 | - | 985,866 | 3.947 | 92.41% | 0.302 | 1.00x | 43.0 | 0.305 |
| pruned (structured 50%) | fp32 | - | 474,122 | 1.900 | 91.90% | 0.179 | 1.69x | 17.6 | 0.114 |
| distilled student | fp32 | - | 98,442 | 0.397 | 92.15% | 0.160 | 1.89x | 17.5 | 0.088 |
| dynamic quantization (baseline) | dynamic int8 | qnnpack | 985,866 | 1.271 | 92.42% | 0.523 | 0.58x | 45.6 | - |
| static quantization (baseline) | static int8 | qnnpack | 985,866 | 0.996 | 92.43% | 0.504 | 0.60x | 28.2 | - |
| pruned + static quantization | static int8 | qnnpack | 474,122 | 0.484 | 91.90% | 0.287 | 1.05x | 8.84 | - |
| distilled + static quantization | static int8 | qnnpack | 98,442 | 0.107 | 92.15% | 0.220 | 1.38x | 7.74 | - |

Accuracy against latency and against size: `results/variants.png`.

### 3.6 Deployment check against the Lab 1 budgets
Budgets: Cloud latency 100 ms and size 500 MB; Edge 50 ms and 50 MB; Mobile 20 ms and 10 MB; TinyML 10 ms and 100 KB (RAM 256 KB).

| variant | size | Cloud | Edge | Mobile | TinyML |
|---|---|---|---|---|---|
| every one of the 12 variants measured (all fp32, dynamic, static and ONNX Runtime versions) | 0.107 to 3.947 MB | fits | fits | fits | size too large |
| distilled student, static int8 (smallest) | file 106.7 KB, ideal int8 payload 99.2 KB, peak activation memory about 13.3 KB | fits | fits | fits | file 6.7% over the budget, payload just under |

The latency budget is met by a large margin on this laptop CPU by every variant (all under 1.3 ms), but that says nothing about
a microcontroller: the student needs 1.99 million multiply-accumulates per image, so a 10 ms limit would require about 200 million per
second on the target chip, which I did not measure.

### 3.7 Deployment decisions
| platform | variant I would deploy | reason from the measurements |
|---|---|---|
| Cloud | baseline with static int8 quantization (batched serving) | same accuracy as float (92.43% against 92.41%), 4x smaller and 1.5x faster at batch 128; accuracy is the priority and every variant fits the budget. Only measured on Apple Silicon, not on x86 servers. |
| Edge | distilled student, fp32 in ONNX Runtime | 92.15% (0.26 points below the baseline) at 0.088 ms per image, 3.5x faster than the baseline in ONNX Runtime, 0.40 MB |
| Mobile | distilled student with static int8 quantization | 0.107 MB (37x smaller than the baseline), 92.15%, 7.7 ms for a batch of 128; small download and memory footprint matter more than single-image speed here |
| TinyML | distilled student with static int8 quantization, not yet deployable as measured | the only variant near the 100 KB limit (99.2 KB payload, 106.7 KB as a PyTorch file) with a small activation memory (13.3 KB); a smaller student or 4-bit weights would be needed for a safe margin and the latency on a real microcontroller is untested |

### 3.8 Individual project milestone (task 6)
Approved and completed. Following approval of the `ARMammadli/azerbaijani-cuisine` dataset (see Lab 6, task 8), the compression, quantization, and ONNX export milestone is implemented in `../project/`: a fine-tuned `ResNet-50` teacher (`89.94%` 5-fold CV, `93.99 MB`, `96.61 ms`) was distilled into a `MobileNetV2` student (`2,230,277` params) and exported as a static INT8 QDQ ONNX model (`2.60 MB`, `3.64 ms` CPU 1t p50, `87.65% ± 3.80%` 5-fold CV). See `../project/report.md`, `../project/model_card.md`, and `../project/data_card.md`.

### 3.9 Limitations
All models come from one seed, and all timings from one Mac with one thread, so the latency conclusions describe PyTorch's qnnpack
kernels and ONNX Runtime on this machine and not every device (an x86 server with fbgemm or a phone with a different int8 library may
behave differently). Latency numbers varied by up to 45% between scripts and by about 5 to 9% within one script, which is why
only large effects are interpreted. Dynamic and static quantization were tested in eager mode, which PyTorch has deprecated.
The calibration experiment used one model and one data set; it does not show how a poor calibration set affects harder tasks.

## 4. Conclusions
1. **Quantization error follows simple rules, and finer scaling helps most when the weights have uneven ranges.** For `conv3.weight`
   the measured 8-bit MSE (5.23e-07) matched the rounding-error formula step^2/12 (5.24e-07), and each bit removed cost about 6 dB:
   33.3 dB at 8 bits and 8.0 dB at 4 bits for per-tensor scaling. Per-channel scaling gave about 5.5 times lower MSE at 8 and 4 bits
   (and 6.6 to 7.5 times for the large `fc1` layer), because the filters of this layer have scales that differ by a factor of 12 (2.0e-04 to
   2.5e-03), so a single scale chosen for the largest filter wastes most of the 255 levels on the small ones: at 4 bits 65.6% of the weights
   became zero per-tensor against 21.7% per-channel. At 2 bits the rule fails (only three levels; 99.8% of weights became zero and the
   reconstruction is almost empty), and accuracy collapsed to 11.7% per-tensor and 40.0% per-channel. In accuracy, 8-bit weights were lossless
   (92.39% and 92.37% against 92.41%), 4-bit lost 0.56 points per-tensor but only 0.13 points per-channel, which is the practical reason to use
   per-channel scaling.
2. **Post-training quantization kept accuracy and shrank the model 3 to 4 times, but on this Mac it did not make a single image faster.**
   Static int8 changed the accuracy by at most 0.02 points for all three models (for example 92.43% against 92.41%) and made the files 3.7 to
   4.0 times smaller (baseline 3.95 to 1.00 MB, student 0.397 to 0.107 MB). Dynamic quantization reached only 3.1 times, because PyTorch can
   quantize only the linear layers dynamically, while the convolutions stay float. Speed depended on the batch size: static int8 was 1.5 to
   2.3 times faster at batch 128 (baseline 43.0 to 28.2 ms, student 17.5 to 7.7 ms), but 0.6 to 0.7 times as fast (slower) for a single image
   (baseline 0.30 to 0.50 ms), and dynamic quantization was slower in both cases. A likely reason, which I did not test, is that for one image
   the float matrix and convolution kernels on this chip are already extremely fast (the single linear layer of Lab 7 needed only 23 microseconds),
   while int8 adds the cost of quantizing and converting the activations between layers, and this overhead only pays off when there is a lot of
   work per call. Calibration changed the recorded activation ranges (for example the scale after the first linear layer was 0.0131 with 500 random
   images and only 0.0085 with noise images, 35% narrower, so larger real activations would be clipped), but the accuracy changed by at most 0.12
   points (92.36% to 92.48%), so for this small model and data set I could not show a large accuracy loss from a poor calibration set. The
   calibration images should still represent the real data, because the observers choose the clipping range from them, and noise images gave the
   lowest accuracy and a different input scale (0.0309 against 0.0111).
3. **The export is exact, and the best variant depends on the platform; a smaller architecture helped more than quantization alone.**
   ONNX export reproduced the PyTorch outputs within 2.7e-05 (limit 1e-4) with identical predictions and accuracy for all three models, and
   ONNX Runtime was faster than PyTorch for the small models (1.5 times for the pruned model and 2.4 times for the student for one image, 0.088
   against 0.214 ms) but not for the large baseline (0.305 against 0.302 ms). Combining methods gave the best size: the distilled student with
   static int8 is 37 times smaller than the baseline (0.107 against 3.947 MB), 5.6 times faster at batch 128 and only 0.26 points less accurate
   (92.15%), while quantizing the baseline alone gave 4 times. Every variant fits the Cloud, Edge and Mobile budgets with a wide margin, so the
   choice there rests on accuracy, memory and throughput, which is why I would pick static int8 for the large model in Cloud batching, the student in
   ONNX Runtime at the Edge and the int8 student on Mobile. Only the int8 student comes close to the TinyML size budget (99.2 KB of payload against 100
   KB), and it would need a smaller model or 4-bit weights (4-bit per-channel weights cost only 0.13 points on the baseline) before I would call it
   deployable there.
