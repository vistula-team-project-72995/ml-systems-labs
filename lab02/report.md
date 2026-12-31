# Lab 2: Vectorized Neural Network from Scratch (NumPy)

## 1. Goal
Implement a vectorized multi-layer perceptron (`tanh` hidden activations + softmax cross-entropy loss) purely in NumPy without autograd frameworks, validate analytical gradients against centered finite differences (`eps = 1e-5`), time forward vs. backward passes, and sweep hidden width and learning rate on scikit-learn Digits.

## 2. Method
- **Environment & seeds:** Package versions saved in `results/versions.txt`. In `src/orchestrate_training.py`, the dataset split uses `train_test_split(X, y, test_size=0.2, random_state=42)` and the gradient-check network uses `seed=72995` (`DeepThreeLayerPerceptron(input_dim=64, hidden_dims=(48, 24), num_classes=10)`).
- **Architecture & layers (`src/core/`):** `AffineDenseLayer`, `tanh` non-linearity with analytical derivative, and `verify_analytic_vs_numeric_gradients(..., eps=1e-5)` evaluating 12 random coordinates across `fc1`, `fc2`, and `fc3`.
- **Training sweep:** 50-epoch grid over hidden width `W` in `{32, 64}` and learning rate `lr` in `{0.005, 0.02, 0.1}`; convergence plot saved in `results/loss_curves.png` and full telemetry in `results/experiment_summary.json`.

## 3. Results

### 3.1 Centered Finite-Difference Gradient Check (`eps = 1e-5`, 12 Coordinates)

| Layer | Coordinate | Analytical Gradient | Numerical Gradient | Relative Error |
| :--- | :--- | ---: | ---: | ---: |
| `fc1` | `(36, 27)` | 4.376580e-03 | 4.376580e-03 | 1.87e-09 |
| `fc1` | `(62, 0)` | -8.047382e-06 | -8.047385e-06 | 1.85e-07 |
| `fc1` | `(35, 10)` | 5.412109e-03 | 5.412108e-03 | 1.05e-09 |
| `fc1` | `(7, 24)` | -9.457066e-05 | -9.457066e-05 | 2.06e-08 |
| `fc2` | `(29, 18)` | -2.307360e-02 | -2.307360e-02 | 1.04e-10 |
| `fc2` | `(13, 25)` | 6.496972e-05 | 6.496972e-05 | 2.62e-08 |
| `fc2` | `(8, 0)` | -3.810087e-04 | -3.810087e-04 | 1.34e-08 |
| `fc2` | `(27, 6)` | 3.338800e-02 | 3.338800e-02 | 6.41e-11 |
| `fc3` | `(11, 6)` | 4.979795e-03 | 4.979795e-03 | 2.96e-09 |
| `fc3` | `(21, 8)` | 2.569105e-03 | 2.569105e-03 | 7.35e-10 |
| `fc3` | `(10, 9)` | 8.149553e-03 | 8.149553e-03 | 2.68e-11 |
| `fc3` | `(7, 5)` | 2.177293e-04 | 2.177293e-04 | 2.96e-08 |

Observed relative error range: `2.68e-11` to `1.85e-07` (all 12 checks passed well below `1e-6`).

### 3.2 Forward vs. Backward Pass Timing

| Metric | Median Latency (ms) |
| :--- | ---: |
| Forward pass | 0.0473 |
| Backward pass | 0.0480 |
| Backward / Forward ratio | 1.02x |

### 3.3 Hyperparameter Sweep (`results/experiment_summary.json`)

| Hidden Width (`W`) | Learning Rate | Epochs | Final Train Loss | Final Test Loss | Final Test Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.005 | 50 | 0.4435 | 0.4577 | 89.26% |
| 32 | 0.02 | 50 | 0.0979 | 0.1525 | 95.19% |
| 32 | 0.1 | 50 | 0.0102 | 0.1183 | 96.30% |
| 64 | 0.005 | 50 | 0.3304 | 0.3580 | 92.41% |
| 64 | 0.02 | 50 | 0.0860 | 0.1397 | 95.93% |
| 64 | 0.1 | 50 | 0.0088 | 0.1035 | 97.41% |

## 4. Three Conclusions
1. **Analytical backpropagation matches finite differences tightly:** Across all 12 sampled coordinates in `fc1`, `fc2`, and `fc3`, relative error stayed between `2.68e-11` and `1.85e-07`, confirming correct chain-rule gradients and matrix transpositions.
2. **Forward and backward latency are nearly balanced at this small scale:** Median backward time (`0.0480 ms`) was `1.02x` the median forward time (`0.0473 ms`), because NumPy dispatch and memory traffic dominate over raw FLOPs for tiny hidden widths.
3. **Learning rate dominates 50-epoch convergence more than doubling width:** Raising `lr` from `0.005` to `0.1` at `W=32` lifted test accuracy from `89.26%` to `96.30%`, whereas doubling width from `32` to `64` at `lr=0.005` moved accuracy from `89.26%` to `92.41%`; the peak run was `W=64, lr=0.1` at `97.41%` test accuracy (`0.1035` test loss).
