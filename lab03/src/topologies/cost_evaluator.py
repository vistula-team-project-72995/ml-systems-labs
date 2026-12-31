import copy
import time
import numpy as np
import torch
from thop import profile as thop_profile


def measure_efficiency_metrics(
    model,
    device="cpu",
    input_shape=(1, 1, 28, 28),
    warmups=20,
    runs=100,
):
    """Quantify parameter count, MACs/FLOPs (via THOP), and median CPU latency."""
    model.eval()
    model.to(device)
    dummy_input = torch.randn(*input_shape, device=device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    profile_model = copy.deepcopy(model).to(device).eval()
    macs, _ = thop_profile(profile_model, inputs=(dummy_input,), verbose=False)
    del profile_model

    latencies_ms = []
    with torch.no_grad():
        for _ in range(warmups):
            _ = model(dummy_input)
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))

    return {
        "parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "param_memory_mb": float(total_params * 4 / (1024 ** 2)),
        "macs": int(macs),
        "flops": int(macs * 2),
        "mflops": float((macs * 2) / 1e6),
        "median_latency_ms": median_ms,
        "p95_latency_ms": p95_ms,
        "latency_ms": median_ms,
    }
