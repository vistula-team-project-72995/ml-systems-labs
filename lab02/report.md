# Lab 2: Neural Network From Scratch

## Goal

Implement a two-hidden-layer ReLU MLP from scratch in NumPy on `load_digits` (`64 -> W -> ReLU -> W -> ReLU -> 10 -> softmax`) for `W=16` and `W=64`, verify analytical gradients via numerical gradient checking, compare learning rates `[0.001, 0.01, 0.1]`, and time forward vs. backward passes.

## Method

- **Data and split:** `load_digits(return_X_y=True)`, scaled by `/ 16`, one-hot encoded, 70/30 stratified split (`random_state=42`, `1257` train / `540` test).
- **Network:** Shapes `(64, W)`, `(W, W)`, `(W, 10)` with zero biases, `N(0, 0.01)` weights, seeds set to `42`.
- **Checks and training:** Verified shape `(32, 10)`, row-sum error `< 1e-6`, untrained loss vs. `ln(10) = 2.302585`, central-difference gradient check (`eps=1e-5`, 10 random weights at `N(0, 0.01)` and `N(0, 0.1)`), 50-epoch mini-batch SGD (`bs=32`), and 100-run median forward/backward timings after 1 warm-up. Versions saved in `results/versions.txt`.

## Results

### Sanity and Gradient Checks

| Width `W` | Params | Max Row-Sum Err | Untrained Loss | Grad Check `N(0,0.01)` | Grad Check `N(0,0.1)` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 1,482 | 2.22e-16 | 2.302595 | 8/10 (`1.00e-05`) | 10/10 (`1.12e-07`) |
| 64 | 8,970 | 3.33e-16 | 2.302623 | 6/10 (`1.07e-05`) | 10/10 (`8.39e-07`) |

### Training Grid (`50` Epochs, Batch `32`, Seed `42`)

| Width `W` | LR | Epoch-1 Loss | Final Loss | Test Acc |
| :---: | :---: | :---: | :---: | :---: |
| 16 | 0.001 | 2.3026 | 2.3026 | 0.1019 |
| 16 | 0.01 | 2.3027 | 2.3026 | 0.1019 |
| 16 | 0.1 | 2.3039 | 1.0352 | 0.3981 |
| 64 | 0.001 | 2.3026 | 2.3025 | 0.1019 |
| 64 | 0.01 | 2.3027 | 2.3025 | 0.1019 |
| 64 | 0.1 | 2.3039 | 0.1482 | 0.8037 |

Loss curves saved to `results/loss_curves.png`.

### Forward vs. Backward Timing (Batch `32`, Median of `100` Runs)

| Width `W` | Forward (us) | Backward (us) | Backward / Forward |
| :---: | :---: | :---: | :---: |
| 16 | 20.42 | 18.00 | 0.88x |
| 64 | 26.23 | 28.75 | 1.10x |

## Three Conclusions in My Own Words

1. **Analytical gradients match finite differences once float64 rounding is respected:** Row sums matched `1.0` to `~1e-16`, untrained loss matched `ln(10) = 2.3026`, and at well-conditioned `N(0, 0.1)` scale **10/10** random weights passed `< 1e-6` relative error at both widths. At `N(0, 0.01)` initialization, tiny early-layer slopes (`~1e-7`) suffer float64 cancellation in `L(+) - L(-)` at `eps=1e-5`.
2. **Small `N(0, 0.01)` weights stall low learning rates under plain SGD:** Neither `lr=0.001` nor `lr=0.01` escaped the `ln(10)` plateau in 50 epochs, whereas `lr=0.1` reached `0.8037` test accuracy at `W=64`, showing wider layers propagate stronger gradients under small-variance initialization.
3. **Matrix multiplications drive backward latency:** Forward does 3 matrix multiplies (`X@W1`, `a1@W2`, `a2@W3`) while backward does 5 (`dz3@W3.T`, `a2.T@dz3`, `dz2@W2.T`, `a1.T@dz2`, `X.T@dz1`) plus masks and reductions. Median ratios were `0.88x` (`W=16`) and `1.10x` (`W=64`), with small-batch Python/NumPy overhead softening the theoretical ~2x ratio.
