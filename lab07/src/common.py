"""Shared code for Lab 7: data, model family, pruning masks, training (plain and distillation), latency and size."""
import copy
import gzip
import io
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("LAB7_SMOKE") == "1"          # tiny synthetic run, only to test the code
LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS = LAB_DIR / "results" / ("_smoke" if SMOKE else "")
CKPT = RESULTS / "checkpoints"
RESULTS.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)
DATA_ROOT = LAB_DIR.parent / "data"                   # repo-level data/ (git-ignored)
EPOCHS = dict(baseline=10, finetune=3, student=10) if not SMOKE else dict(baseline=4, finetune=1, student=3)
MEAN, STD = 0.2860, 0.3530
MIN_VALID_ACC = 0.0 if SMOKE else 0.5                # below this a trained model is considered collapsed/broken
ASSUMED_POWER_W = 5.0                                 # ASSUMPTION used for the energy estimate (not measured)
PRUNABLE = ["conv1.weight", "conv2.weight", "conv3.weight", "fc1.weight", "fc2.weight"]


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------ data
def load_fashion(val_size=5000, seed=42):
    """Fashion-MNIST as in-memory tensors: 55,000 train / 5,000 validation / 10,000 test."""
    if SMOKE:
        g = torch.Generator().manual_seed(0)
        protos = torch.rand(10, 1, 28, 28, generator=g)
        def fake(n):
            y = torch.randint(0, 10, (n,), generator=g)
            return 0.6 * protos[y] + 0.4 * torch.rand(n, 1, 28, 28, generator=g), y
        X, y = fake(4500); Xte, yte = fake(1000); val_size = 500
    else:
        from torchvision import datasets
        tr = datasets.FashionMNIST(str(DATA_ROOT), train=True, download=True)
        te = datasets.FashionMNIST(str(DATA_ROOT), train=False, download=True)
        X, y = ((tr.data.float() / 255 - MEAN) / STD).unsqueeze(1), tr.targets.clone()
        Xte, yte = ((te.data.float() / 255 - MEAN) / STD).unsqueeze(1), te.targets.clone()
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    va, tr_idx = perm[:val_size], perm[val_size:]
    return dict(Xtr=X[tr_idx], ytr=y[tr_idx], Xva=X[va], yva=y[va], Xte=Xte, yte=yte)


# ----------------------------------------------------------------------------------- model
class FlexCNN(nn.Module):
    """3 conv layers (3x3, each followed by ReLU + 2x2 max-pool) and 2 fully connected layers.
    FlexCNN()                       = oversized baseline, 985,866 parameters
    FlexCNN(16, 32, 64, 128, 0.0)   = student, 98,442 parameters
    Structured pruning builds a narrower FlexCNN, so filters are really removed."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=768, dropout=0.3, num_classes=10):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = nn.Conv2d(1, c1, 3, padding=1), nn.Conv2d(c1, c2, 3, padding=1), nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1, self.fc2 = nn.Linear(c3 * 3 * 3, hidden), nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(dropout)
        self.spec = dict(c1=c1, c2=c2, c3=c3, hidden=hidden, dropout=dropout)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)   # 7 -> 3
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))


def make_student():
    return FlexCNN(16, 32, 64, 128, dropout=0.0)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model):
    return sum((p != 0).sum().item() for p in model.parameters())


def prunable_zero_fraction(model):
    sd = model.state_dict()
    tot = sum(sd[n].numel() for n in PRUNABLE)
    return sum((sd[n] == 0).sum().item() for n in PRUNABLE) / tot


def macs(model, effective=False):
    """Multiply-accumulates per image. effective=True counts only non-zero weights (what a perfect sparse kernel would do)."""
    sd, total = model.state_dict(), 0
    for name, hw in [("conv1.weight", 28 * 28), ("conv2.weight", 14 * 14), ("conv3.weight", 7 * 7), ("fc1.weight", 1), ("fc2.weight", 1)]:
        w = sd[name]
        total += hw * ((w != 0).sum().item() if effective else w.numel())
    return total


def save_model(model, name, **extra):
    torch.save({"spec": model.spec, "state": model.state_dict(), **extra}, CKPT / f"{name}.pt")


def load_model(name):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    m = FlexCNN(**ck["spec"])
    m.load_state_dict(ck["state"])
    return m.eval()


# --------------------------------------------------------------------------------- pruning
def make_masks(model, mode, sparsity):
    """Magnitude pruning: rank |w|, drop the smallest fraction. mode = 'global' (one threshold for all layers)
    or 'layerwise' (each layer pruned to the same sparsity)."""
    sd = {n: model.state_dict()[n] for n in PRUNABLE}
    if sparsity <= 0:
        return {n: torch.ones_like(w) for n, w in sd.items()}
    if mode == "global":
        allw = torch.cat([w.abs().flatten() for w in sd.values()])
        thr = torch.kthvalue(allw, max(1, int(sparsity * allw.numel()))).values
        return {n: (w.abs() > thr).float() for n, w in sd.items()}
    return {n: (w.abs() > torch.kthvalue(w.abs().flatten(), max(1, int(sparsity * w.numel()))).values).float() for n, w in sd.items()}


def apply_masks(model, masks):
    named = dict(model.named_parameters())
    with torch.no_grad():
        for n, m in masks.items():
            named[n].mul_(m)


def filter_keep(model, frac):
    """Indices of the filters kept in each conv layer after removing the `frac` lowest-L2-norm filters."""
    keep = []
    for c in [model.conv1, model.conv2, model.conv3]:
        norms = c.weight.detach().flatten(1).norm(dim=1)
        n_keep = max(1, c.out_channels - int(round(frac * c.out_channels)))
        keep.append(norms.argsort(descending=True)[:n_keep].sort().values)
    return keep


def prune_filters(model, frac):
    """Structured pruning: remove the lowest-L2-norm filters of every conv layer and build a narrower network
    (also removes the matching input channels of the next layer / the matching columns of fc1)."""
    keep = filter_keep(model, frac)
    new = FlexCNN(len(keep[0]), len(keep[1]), len(keep[2]), model.fc1.out_features, model.drop.p)
    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[keep[0]]); new.conv1.bias.copy_(model.conv1.bias[keep[0]])
        new.conv2.weight.copy_(model.conv2.weight[keep[1]][:, keep[0]]); new.conv2.bias.copy_(model.conv2.bias[keep[1]])
        new.conv3.weight.copy_(model.conv3.weight[keep[2]][:, keep[1]]); new.conv3.bias.copy_(model.conv3.bias[keep[2]])
        cols = (keep[2][:, None] * 9 + torch.arange(9)[None, :]).flatten()   # flatten order is (channel, h, w), 3x3 maps
        new.fc1.weight.copy_(model.fc1.weight[:, cols]); new.fc1.bias.copy_(model.fc1.bias)
        new.fc2.weight.copy_(model.fc2.weight); new.fc2.bias.copy_(model.fc2.bias)
    return new


def zero_filters(model, frac):
    """Same-size model in which the removed filters are zeroed (weights AND bias). Its outputs must equal those of
    prune_filters(model, frac): this is the correctness check for the physical removal."""
    keep, m = filter_keep(model, frac), copy.deepcopy(model)
    with torch.no_grad():
        for c, k in zip([m.conv1, m.conv2, m.conv3], keep):
            drop = torch.ones(c.out_channels, dtype=torch.bool); drop[k] = False
            c.weight[drop] = 0; c.bias[drop] = 0
    return m


# ---------------------------------------------------------------------------- train / eval
def kd_loss(student_logits, teacher_logits, y, T=4.0, alpha=0.5, reverse=False):
    """alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(...).
    Standard (Hinton) direction: KL(softmax(teacher/T) || softmax(student/T)).
    reverse=True is the literal reading of the manual: KL(softmax(student/T) || softmax(teacher/T))."""
    ce = F.cross_entropy(student_logits, y)
    log_s, log_t = F.log_softmax(student_logits / T, 1), F.log_softmax(teacher_logits / T, 1)
    if reverse:
        kl = F.kl_div(log_t, log_s.exp(), reduction="batchmean")   # sum p_s (log p_s - log p_t)
    else:
        kl = F.kl_div(log_s, log_t.exp(), reduction="batchmean")   # sum p_t (log p_t - log p_s)
    return alpha * ce + (1 - alpha) * T * T * kl


@torch.no_grad()
def logits_of(model, X, bs=1000):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def accuracy(model, X, y):
    return (logits_of(model, X).argmax(1) == y).float().mean().item()


def train(model, data, epochs, lr, wd=0.0, bs=128, seed=42, masks=None, teacher_logits=None, kd_reverse=False,
          T=4.0, alpha=0.5, warmup=0, tag=""):
    """SGD + momentum 0.9, cosine decay per epoch (closed form, eta_min = 0), full epochs over the 55k training images.
    warmup: number of initial steps over which the learning rate ramps up linearly (needed for distillation: with a
            very confident teacher the first steps at full learning rate can collapse the student).
    masks: fixed pruning masks (gradients and weights are masked, so pruned weights stay exactly zero).
    teacher_logits: precomputed teacher outputs for every training image -> distillation loss."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    gen = torch.Generator().manual_seed(seed)
    N, named, hist, gstep = len(data["Xtr"]), dict(model.named_parameters()), [], 0
    t_all = time.perf_counter()
    for ep in range(epochs):
        model.train()
        lr_ep = 0.5 * lr * (1 + math.cos(math.pi * ep / epochs))
        perm, t0, loss_sum, steps = torch.randperm(N, generator=gen), time.perf_counter(), 0.0, 0
        for i in range(0, N - bs + 1, bs):
            for g in opt.param_groups:
                g["lr"] = lr_ep * (min(1.0, (gstep + 1) / warmup) if warmup else 1.0)
            idx = perm[i:i + bs]
            x, y = data["Xtr"][idx], data["ytr"][idx]
            out = model(x)
            loss = F.cross_entropy(out, y) if teacher_logits is None else kd_loss(out, teacher_logits[idx], y, T, alpha, kd_reverse)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if masks:
                for n, m in masks.items():
                    named[n].grad.mul_(m)
            opt.step()
            if masks:
                apply_masks(model, masks)
            loss_sum += loss.item(); steps += 1; gstep += 1
        rec = dict(epoch=ep + 1, train_loss=loss_sum / steps, val_acc=accuracy(model, data["Xva"], data["yva"]), epoch_time_s=time.perf_counter() - t0)
        hist.append(rec)
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss {rec['train_loss']:.4f} val acc {rec['val_acc']:.4f} ({rec['epoch_time_s']:.1f}s)", flush=True)
    return hist, time.perf_counter() - t_all


# ------------------------------------------------------------------------------- latency
def latency_ms(model, batch=1, repeats=100, warmup=20, threads=1):
    """Median (and p95) wall-clock time of one forward pass, in ms. Single thread by default."""
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    ts = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(repeats):
            t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1e3)
    torch.set_num_threads(prev)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


class CSRLinear(nn.Module):
    """Linear layer whose weight is stored in CSR sparse format (only non-zeros are multiplied)."""

    def __init__(self, lin):
        super().__init__()
        self.w = lin.weight.detach().to_sparse_csr()
        self.b = lin.bias.detach()

    def forward(self, x):
        return torch.mm(self.w, x.t().contiguous()).t() + self.b


def to_csr_fc(model):
    m = copy.deepcopy(model).eval()
    m.fc1, m.fc2 = CSRLinear(m.fc1), CSRLinear(m.fc2)
    return m


# ---------------------------------------------------------------------------------- size
def size_report(model):
    """Bytes on disk: dense float32 state dict, the same gzip-compressed, and a CSR sparse format
    (values + int32 column indices + row pointers for every weight tensor; biases stay dense)."""
    from scipy import sparse
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    dense, gz = buf.getbuffer().nbytes, len(gzip.compress(buf.getvalue(), compresslevel=6))
    arrays = {}
    for name, t in model.state_dict().items():
        a = t.numpy()
        if a.ndim > 1:
            c = sparse.csr_matrix(a.reshape(a.shape[0], -1))
            arrays[name + ".data"], arrays[name + ".idx"], arrays[name + ".ptr"] = c.data.astype(np.float32), c.indices.astype(np.int32), c.indptr.astype(np.int32)
        else:
            arrays[name] = a
    out = io.BytesIO(); np.savez(out, **arrays)
    return dict(dense_bytes=dense, gzip_bytes=gz, csr_bytes=out.getbuffer().nbytes)
