"""Lab 5, task 4: verify the scalar engine against PyTorch autograd and numerical gradients.

Main expression of the lab:  ((a*b + c)**2).relu().sum()
Two extra expressions check things the main one cannot:
  * a ReLU that is actually inactive for some elements,
  * a node used more than once (gradient ACCUMULATION, not overwriting).
All three tensors are float64; the pass criterion is max |difference| < 1e-6.
"""
import csv

import numpy as np
import torch

from autograd_engine import Value, sum_values
from common import RESULTS_DIR, set_seed

TOL = 1e-6
EPS = 1e-5  # step of the central finite difference


# --- the three expressions, written once per framework ------------------------------
def main_engine(a, b, c):
    return sum_values([((x * y + z) ** 2).relu() for x, y, z in zip(a, b, c)])


def main_torch(a, b, c):
    return ((a * b + c) ** 2).relu().sum()


def main_numpy(a, b, c):
    return np.maximum((a * b + c) ** 2, 0.0).sum()


def relu_engine(a, b, c):
    return sum_values([((x * y + z).relu()) ** 2 for x, y, z in zip(a, b, c)])


def relu_torch(a, b, c):
    return ((a * b + c).relu() ** 2).sum()


def relu_numpy(a, b, c):
    return (np.maximum(a * b + c, 0.0) ** 2).sum()


def reuse_engine(a, b, c):  # a and b are each used twice -> gradients must add up
    return sum_values([x * x + x * y + y for x, y in zip(a, b)])


def reuse_torch(a, b, c):
    return (a * a + a * b + b).sum()


def reuse_numpy(a, b, c):
    return (a * a + a * b + b).sum()


CASES = [
    ("((a*b + c)**2).relu().sum()  [lab expression]", main_engine, main_torch, main_numpy),
    ("((a*b + c).relu()**2).sum()  [active/inactive ReLU]", relu_engine, relu_torch, relu_numpy),
    ("(a*a + a*b + b).sum()  [node reuse / accumulation]", reuse_engine, reuse_torch, reuse_numpy),
]


def numerical_grad(f, arrays, k):
    """Central difference d f / d arrays[k][i] for every element i."""
    g = np.zeros_like(arrays[k])
    for i in range(arrays[k].size):
        plus = [x.copy() for x in arrays]
        minus = [x.copy() for x in arrays]
        plus[k][i] += EPS
        minus[k][i] -= EPS
        g[i] = (f(*plus) - f(*minus)) / (2 * EPS)
    return g


def run_case(name, f_engine, f_torch, f_numpy, n=8):
    a0, b0, c0 = (np.random.randn(n) for _ in range(3))  # float64
    arrays = [a0, b0, c0]

    # scalar engine
    vals = [[Value(v) for v in arr] for arr in arrays]
    out_engine = f_engine(*vals)
    out_engine.backward()
    g_engine = [np.array([v.grad for v in vs]) for vs in vals]

    # PyTorch autograd
    ts = [torch.tensor(arr, dtype=torch.float64, requires_grad=True) for arr in arrays]
    out_torch = f_torch(*ts)
    out_torch.backward()
    g_torch = [t.grad.numpy() if t.grad is not None else np.zeros(n) for t in ts]  # unused input -> grad None

    # numerical gradient
    g_num = [numerical_grad(f_numpy, arrays, k) for k in range(3)]

    d_et = max(np.abs(g_engine[k] - g_torch[k]).max() for k in range(3))
    d_en = max(np.abs(g_engine[k] - g_num[k]).max() for k in range(3))
    d_tn = max(np.abs(g_torch[k] - g_num[k]).max() for k in range(3))
    d_fwd = abs(out_engine.data - out_torch.item())
    passed = max(d_et, d_en, d_tn, d_fwd) < TOL
    return dict(expression=name, forward_abs_diff=d_fwd, engine_vs_torch=d_et,
                engine_vs_numeric=d_en, torch_vs_numeric=d_tn, passed=passed)


def main():
    set_seed(42)
    rows = [run_case(*case) for case in CASES]
    path = RESULTS_DIR / "gradient_check.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['expression']}\n   fwd {r['forward_abs_diff']:.2e} | engine-vs-torch {r['engine_vs_torch']:.2e} "
              f"| engine-vs-numeric {r['engine_vs_numeric']:.2e} | torch-vs-numeric {r['torch_vs_numeric']:.2e} "
              f"| PASS={r['passed']}")
    assert all(r["passed"] for r in rows), "gradient check failed (>= 1e-6)"
    print(f"\nAll checks passed (max abs difference < {TOL}). Saved {path}")


if __name__ == "__main__":
    main()
