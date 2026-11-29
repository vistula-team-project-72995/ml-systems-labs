"""Lab 5, task 5: train a 2 -> 8 -> 1 network (ReLU hidden, sigmoid output, BCE loss) on make_moons
with (a) our scalar autograd engine and (b) PyTorch, from IDENTICAL initial weights.

Protocol: full-batch gradient descent, same lr and epochs for both frameworks, float64 in both,
1 warm-up run + 5 timed runs, median reported.
"""
import csv
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from autograd_engine import Value, sum_values
from common import RESULTS_DIR, set_seed

HIDDEN, EPOCHS, LR, RUNS = 8, 100, 2.0, 5


def load_data():
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def initial_weights():
    """PyTorch default init (seeded); the scalar engine starts from exactly the same numbers."""
    set_seed(42)
    l1, l2 = nn.Linear(2, HIDDEN).double(), nn.Linear(HIDDEN, 1).double()
    return (l1.weight.detach().numpy().copy(), l1.bias.detach().numpy().copy(),
            l2.weight.detach().numpy().copy(), l2.bias.detach().numpy().copy())


# ------------------------------------------------------------------ scalar-engine model
class ScalarMLP:
    def __init__(self, w1, b1, w2, b2):
        self.w1 = [[Value(v) for v in row] for row in w1]
        self.b1 = [Value(v) for v in b1]
        self.w2 = [Value(v) for v in w2[0]]
        self.b2 = Value(b2[0])
        self.params = [p for row in self.w1 for p in row] + self.b1 + self.w2 + [self.b2]

    def forward(self, x0, x1):
        hidden = [(w[0] * x0 + w[1] * x1 + b).relu() for w, b in zip(self.w1, self.b1)]
        z = sum_values([w * h for w, h in zip(self.w2, hidden)]) + self.b2
        return z.sigmoid()

    def loss(self, X, y):
        terms = []
        for (x0, x1), t in zip(X, y):
            p = self.forward(x0, x1)
            terms.append(-(t * p.log() + (1.0 - t) * (1.0 - p).log()))  # binary cross-entropy
        return sum_values(terms) * (1.0 / len(terms))

    def predict_proba(self, X):  # plain-numpy forward for evaluation / plotting
        w1 = np.array([[v.data for v in row] for row in self.w1])
        b1 = np.array([v.data for v in self.b1])
        w2 = np.array([v.data for v in self.w2])
        h = np.maximum(X @ w1.T + b1, 0.0)
        return 1.0 / (1.0 + np.exp(-(h @ w2 + self.b2.data)))


def train_scalar(init, X, y, epochs=EPOCHS, lr=LR):
    model = ScalarMLP(*init)
    losses = []
    for _ in range(epochs):
        loss = model.loss(X, y)           # forward: builds the graph
        for p in model.params:            # grads accumulate, so zero them before every backward
            p.grad = 0.0
        loss.backward()                   # backward: topological sort + chain rule
        for p in model.params:
            p.data -= lr * p.grad
        losses.append(loss.data)
    return model, losses


# ------------------------------------------------------------------------ PyTorch model
def train_torch(init, X, y, epochs=EPOCHS, lr=LR):
    w1, b1, w2, b2 = (torch.tensor(a) for a in init)
    model = nn.Sequential(nn.Linear(2, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1), nn.Sigmoid()).double()
    with torch.no_grad():
        model[0].weight.copy_(w1); model[0].bias.copy_(b1)
        model[2].weight.copy_(w2); model[2].bias.copy_(b2)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float64).unsqueeze(1)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = criterion(model(Xt), yt)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def timed(fn, runs=RUNS):
    fn()  # warm-up
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), samples


def accuracy(prob, y):
    return float(((prob > 0.5).astype(int) == y).mean())


def main():
    X_tr, X_te, y_tr, y_te = load_data()
    init = initial_weights()
    print(f"train {X_tr.shape}, test {X_te.shape}, epochs={EPOCHS}, lr={LR}")

    t_scalar, all_scalar = timed(lambda: train_scalar(init, X_tr.tolist(), y_tr.tolist()))
    t_torch, all_torch = timed(lambda: train_torch(init, X_tr, y_tr))

    m_s, loss_s = train_scalar(init, X_tr.tolist(), y_tr.tolist())
    m_t, loss_t = train_torch(init, X_tr, y_tr)
    with torch.no_grad():
        p_t_te = m_t(torch.tensor(X_te)).numpy().ravel()
    p_s_te = m_s.predict_proba(X_te)
    acc_s, acc_t = accuracy(p_s_te, y_te), accuracy(p_t_te, y_te)
    max_loss_diff = float(np.abs(np.array(loss_s) - np.array(loss_t)).max())

    rows = [
        dict(framework="own scalar autograd engine", median_train_s=t_scalar, ms_per_epoch=1e3 * t_scalar / EPOCHS,
             final_train_loss=loss_s[-1], test_accuracy=acc_s, speed_vs_torch="1.0x (baseline)" ),
        dict(framework="PyTorch (nn.Module + autograd)", median_train_s=t_torch, ms_per_epoch=1e3 * t_torch / EPOCHS,
             final_train_loss=loss_t[-1], test_accuracy=acc_t, speed_vs_torch=""),
    ]
    slowdown = t_scalar / t_torch
    rows[0]["speed_vs_torch"] = f"{slowdown:.0f}x slower"
    rows[1]["speed_vs_torch"] = "1x"
    with open(RESULTS_DIR / "moons_speed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(RESULTS_DIR / "moons_speed_all_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "scalar_engine_s", "pytorch_s"])
        for i, (a, b) in enumerate(zip(all_scalar, all_torch), 1):
            w.writerow([i, f"{a:.6f}", f"{b:.6f}"])

    print(f"scalar engine : median {t_scalar:.3f}s | final loss {loss_s[-1]:.6f} | test acc {acc_s:.4f}")
    print(f"PyTorch       : median {t_torch:.4f}s | final loss {loss_t[-1]:.6f} | test acc {acc_t:.4f}")
    print(f"slowdown {slowdown:.0f}x | max |loss_scalar - loss_torch| over all epochs = {max_loss_diff:.2e}")

    # ---- figure: loss curves + decision boundary of the scalar-engine model
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(loss_s, label="own engine", lw=3, alpha=0.5)
    ax[0].plot(loss_t, "--", label="PyTorch", lw=1.5)
    ax[0].set(xlabel="epoch", ylabel="train BCE loss", title=f"Loss curves (max diff {max_loss_diff:.1e})")
    ax[0].legend()
    gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.1, 1.6, 200))
    grid = np.c_[gx.ravel(), gy.ravel()]
    ax[1].contourf(gx, gy, m_s.predict_proba(grid).reshape(gx.shape), levels=20, cmap="RdBu", alpha=0.6)
    ax[1].scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap="RdBu", edgecolor="k", s=18)
    ax[1].set(title=f"Own engine: decision regions, test acc {acc_s:.3f}", xlabel="x1", ylabel="x2")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "moons_training.png", dpi=130)


if __name__ == "__main__":
    main()
