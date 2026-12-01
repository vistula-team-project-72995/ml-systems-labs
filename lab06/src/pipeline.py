"""Building blocks shared by every Lab 6 script: config handling, data, model, optimiser/scheduler,
one training epoch (with per-phase timers) and evaluation."""
import contextlib
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset, Subset, random_split

LAB_DIR = Path(__file__).resolve().parent.parent
MEAN, STD = 0.2860, 0.3530  # Fashion-MNIST training-set statistics


def resolve(path) -> Path:
    """Config paths are relative to lab06/."""
    p = Path(path)
    return p if p.is_absolute() else (LAB_DIR / p).resolve()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------------- config
def load_config(path, overrides=()):
    """Load the YAML file and apply command-line overrides such as `data.batch_size=64`."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides or ():
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


# ------------------------------------------------------------------------------------ model
class UmudConvClassifier(nn.Module):
    """Best model of Lab 3 (identical architecture): Conv(1,20,5)-ReLU-MaxPool-Conv(20,40,3)-ReLU-AdaptiveAvgPool(4x4)-FC64-FC10.
    It has no BatchNorm, so gradient accumulation is mathematically equivalent to a larger batch."""

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 20, kernel_size=5, stride=1, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(20, 40, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(40 * 4 * 4, 64), nn.ReLU(inplace=True),
                                        nn.Linear(64, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"umud_conv_classifier": UmudConvClassifier}


def build_model(cfg):
    return MODELS[cfg["model"]["name"]]()


# ------------------------------------------------------------------------------------ data
class SyntheticFashion(Dataset):
    """Random class-prototype images. ONLY used to smoke-test the code when the real data is unavailable."""

    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        protos = torch.rand(10, 1, 28, 28, generator=g)
        self.y = torch.randint(0, 10, (n,), generator=g)
        self.x = 0.6 * protos[self.y] + 0.4 * torch.rand(n, 1, 28, 28, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def build_datasets(cfg):
    d = cfg["data"]
    if d.get("synthetic"):
        full, test = SyntheticFashion(d.get("train_subset") or 6000, 0), SyntheticFashion(1000, 1)
    else:
        from torchvision import datasets, transforms
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
        root = resolve(d["root"])
        full = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=tf)
        test = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=tf)
        if d.get("train_subset"):
            full = Subset(full, range(d["train_subset"]))
    gen = torch.Generator().manual_seed(cfg["seed"])
    train, val = random_split(full, [len(full) - d["val_size"], d["val_size"]], generator=gen)
    return train, val, test


def build_loaders(cfg, train, val, test):
    d = cfg["data"]
    nw = d["num_workers"]
    gen = torch.Generator().manual_seed(cfg["seed"])  # owns the shuffling order -> saved in checkpoints
    train_loader = DataLoader(train, batch_size=d["batch_size"], shuffle=True, drop_last=True, generator=gen,
                              num_workers=nw, persistent_workers=nw > 0)
    val_loader = DataLoader(val, batch_size=1000, shuffle=False)
    test_loader = DataLoader(test, batch_size=1000, shuffle=False)
    return train_loader, val_loader, test_loader, gen


# ------------------------------------------------------------------ optimiser and scheduler
def build_optimizer(cfg, params):
    o = cfg["optimizer"]
    if o["name"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=o.get("momentum", 0.9), weight_decay=o.get("weight_decay", 0.0))
    if o["name"] == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=o.get("weight_decay", 0.0))
    raise ValueError(f"unknown optimizer {o['name']}")


def build_scheduler(cfg, opt):
    s, name = cfg["scheduler"], cfg["scheduler"]["name"]
    if name == "none":
        return None
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s.get("t_max") or cfg["train"]["epochs"])
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"], patience=s["patience"])
    raise ValueError(f"unknown scheduler {name}")


# ------------------------------------------------------------------------- epoch and eval
def train_one_epoch(model, loader, opt, criterion, device, accum=1, labels=False):
    """One training epoch with gradient accumulation and per-phase wall-clock timers.

    `labels=True` wraps the four phases in torch.profiler.record_function so torch.profiler can attribute time.
    """
    rf = torch.profiler.record_function if labels else (lambda name: contextlib.nullcontext())
    model.train()
    t = {"data": 0.0, "forward": 0.0, "backward": 0.0, "step": 0.0}
    loss_sum, correct, seen, i = 0.0, 0, 0, 0
    opt.zero_grad(set_to_none=True)
    it = iter(loader)
    start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        with rf("data_loading"):
            batch = next(it, None)
            if batch is not None:
                x, y = batch[0].to(device), batch[1].to(device)
        if batch is None:
            break
        t1 = time.perf_counter()
        with rf("forward"):
            out = model(x)
            loss = criterion(out, y)
        t2 = time.perf_counter()
        with rf("backward"):
            (loss / accum).backward()          # gradients ACCUMULATE in .grad until the optimiser step
        t3 = time.perf_counter()
        i += 1
        with rf("optimizer_step"):
            if i % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        t4 = time.perf_counter()
        t["data"] += t1 - t0; t["forward"] += t2 - t1; t["backward"] += t3 - t2; t["step"] += t4 - t3
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
    opt.zero_grad(set_to_none=True)             # drop an incomplete accumulation group at the end of the epoch
    elapsed = time.perf_counter() - start
    return dict(train_loss=loss_sum / seen, train_acc=correct / seen, epoch_time_s=elapsed,
                throughput=seen / elapsed, data_wait_s=t["data"], forward_s=t["forward"],
                backward_s=t["backward"], step_s=t["step"], samples=seen)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
    return loss_sum / seen, correct / seen


def peak_rss_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


# ----------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, opt, sched, epoch, history, gen, run_id):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None, "history": history, "mlflow_run_id": run_id,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "loader": gen.get_state()},
    }, path)


def load_checkpoint(path, model, opt, sched, gen):
    ck = torch.load(path, map_location="cpu", weights_only=False)  # our own file: contains RNG states
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    if sched is not None and ck["scheduler"] is not None:
        sched.load_state_dict(ck["scheduler"])
    random.setstate(ck["rng"]["python"])
    np.random.set_state(ck["rng"]["numpy"])
    torch.set_rng_state(ck["rng"]["torch"])
    gen.set_state(ck["rng"]["loader"])
    return ck


# ----------------------------------------------------------------------------------- mlflow
def mlflow_experiment(cfg):
    """Local SQLite-backed MLflow store inside lab06/results (no server needed)."""
    import mlflow  # imported lazily: DataLoader workers re-import this module on macOS (spawn)
    m = cfg["mlflow"]
    db, art = resolve(m["db"]), resolve(m["artifact_dir"])
    db.parent.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    exp = mlflow.get_experiment_by_name(m["experiment"])
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(m["experiment"], artifact_location=art.as_uri())
    return mlflow, exp_id
