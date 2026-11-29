"""Shared helpers for Lab 5: seeding, paths and the timing protocol from the lab manual."""
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Seeds required by the global rules of the lab manual."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def median_time(fn, repeats: int = 5, warmup: int = 1, inner: int = 1) -> float:
    """Manual timing protocol: warm up, repeat >= 5 times, report the MEDIAN.

    Each repeat calls `fn` `inner` times; the returned value is seconds per call.
    """
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        samples.append((time.perf_counter() - t0) / inner)
    return statistics.median(samples)
