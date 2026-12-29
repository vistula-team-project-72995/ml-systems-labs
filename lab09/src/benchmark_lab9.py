import copy
import gc
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO_ROOT / "lab07" / "src"))

import common as c7

ONNX_PATH = REPO_ROOT / "lab08" / "results" / "onnx" / "baseline.onnx"
SEED = 42
WARMUP = 10
REPS = 100
COLD_RUNS = 5
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
MAX_CPUS = os.cpu_count() or 8
THREAD_COUNTS = sorted(set([1, 2, 4, 8, MAX_CPUS]))
INTERLEAVED_ROUNDS = 10
COUNTRY_ISO = "POL"

PEAK_BW_GBPS = 200.0
PEAK_NEON_6P_GFLOPS = 614.4
REF_AMX_M1_GFLOPS = 1360.0


def set_all_seeds(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if hasattr(c7, "set_seed"):
        c7.set_seed(seed)


def stats_dict(samples_ms):
    arr = np.asarray(samples_ms, dtype=np.float64)
    p25, p50, p75, p95, p99 = np.percentile(arr, [25, 50, 75, 95, 99])
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean_ms": mean,
        "std_ms": std,
        "min_ms": float(arr.min()),
        "p25_ms": float(p25),
        "p50_ms": float(p50),
        "p75_ms": float(p75),
        "iqr_ms": float(p75 - p25),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": float(arr.max()),
        "cv": (std / mean) if mean > 0 else 0.0,
    }


def bootstrap_ci(data, stat_fn=np.median, n_boot=10000, alpha=0.05, seed=SEED):
    rng = np.random.default_rng(seed)
    arr = np.asarray(data, dtype=np.float64)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = stat_fn(arr[idx], axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def cliffs_delta(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (a.size * b.size))


def make_ort_session(onnx_path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(num_threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def time_pt(model, x_pt, warmup=WARMUP, reps=REPS):
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x_pt)
        out = np.empty(reps, dtype=np.float64)
        for i in range(reps):
            t0 = time.perf_counter_ns()
            _ = model(x_pt)
            t1 = time.perf_counter_ns()
            out[i] = (t1 - t0) / 1e6
    return out


def time_ort(sess, in_name, x_np, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        _ = sess.run(None, {in_name: x_np})
    out = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        _ = sess.run(None, {in_name: x_np})
        t1 = time.perf_counter_ns()
        out[i] = (t1 - t0) / 1e6
    return out


def get_train_test(data):
    Xte, yte = data["Xte"], data["yte"]
    for xk, yk in [("Xtr", "ytr"), ("X_train", "y_train"), ("Xtrain", "ytrain")]:
        if xk in data and yk in data:
            return data[xk], data[yk], Xte, yte, f"lab07.common.load_fashion()[{xk},{yk}]"
    from torchvision import datasets, transforms
    ds = datasets.FashionMNIST(root=str(REPO_ROOT / "data"), train=True, download=False, transform=transforms.ToTensor())
    Xtr = ds.data.float().unsqueeze(1) / 255.0
    if float(Xte.min()) < -0.1:
        mu, sd = float(Xte.mean()), float(Xte.std())
        Xtr = (Xtr - mu) / max(sd, 1e-6)
    return Xtr, ds.targets.long(), Xte, yte, "torchvision FashionMNIST train"


def estimate_cnn_flops_bytes(model, batch_size):
    flops = 0
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    act_bytes = 0
    handles = []

    def hook(mod, inp, out):
        nonlocal flops, act_bytes
        if isinstance(mod, nn.Conv2d):
            kh, kw = mod.kernel_size
            cin = mod.in_channels // mod.groups
            flops += 2 * out.numel() * cin * kh * kw
            act_bytes += inp[0].numel() * inp[0].element_size() + out.numel() * out.element_size()
        elif isinstance(mod, nn.Linear):
            flops += 2 * inp[0].shape[0] * mod.in_features * mod.out_features
            act_bytes += inp[0].numel() * inp[0].element_size() + out.numel() * out.element_size()

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_hook(hook))
    with torch.inference_mode():
        _ = model(torch.zeros(batch_size, 1, 28, 28))
    for h in handles:
        h.remove()
    return flops, param_bytes + act_bytes


def worker_cold_pt():
    t0 = time.perf_counter_ns()
    import torch as _t
    import sys as _s
    from pathlib import Path as _P
    _t.set_num_threads(1)
    _s.path.insert(0, str(_P(__file__).resolve().parent.parent.parent / "lab07" / "src"))
    import common as _c7
    t1 = time.perf_counter_ns()
    m = _c7.load_model("baseline").eval()
    _t.manual_seed(42)
    x = _t.randn(1, 1, 28, 28)
    t2 = time.perf_counter_ns()
    calls = []
    with _t.inference_mode():
        for _ in range(25):
            a = time.perf_counter_ns()
            _ = m(x)
            b = time.perf_counter_ns()
            calls.append((b - a) / 1e6)
    print(json.dumps({"import_ms": (t1 - t0) / 1e6, "load_ms": (t2 - t1) / 1e6, "calls_ms": calls}))


def worker_cold_ort():
    t0 = time.perf_counter_ns()
    import numpy as _np
    import onnxruntime as _ort
    t1 = time.perf_counter_ns()
    so = _ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = _ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = _ort.InferenceSession(str(ONNX_PATH), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = _np.random.default_rng(42).standard_normal((1, 1, 28, 28), dtype=_np.float32)
    t2 = time.perf_counter_ns()
    calls = []
    for _ in range(25):
        a = time.perf_counter_ns()
        _ = sess.run(None, {in_name: x})
        b = time.perf_counter_ns()
        calls.append((b - a) / 1e6)
    print(json.dumps({"import_ms": (t1 - t0) / 1e6, "load_ms": (t2 - t1) / 1e6, "calls_ms": calls}))


def worker_thread(threads_str):
    t = int(threads_str)
    torch.set_num_threads(t)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    set_all_seeds(SEED)
    model = c7.load_model("baseline").eval()
    sess = make_ort_session(ONNX_PATH, t)
    in_name = sess.get_inputs()[0].name
    res = []
    for b in (1, 128):
        x_pt = torch.randn(b, 1, 28, 28, dtype=torch.float32)
        x_np = x_pt.numpy()
        pt_ms = time_pt(model, x_pt)
        ort_ms = time_ort(sess, in_name, x_np)
        for rt, arr in [("PyTorch", pt_ms), ("ONNX Runtime", ort_ms)]:
            st = stats_dict(arr)
            st.update({"runtime": rt, "threads": t, "batch_size": b, "throughput_sps": b / (st["p50_ms"] / 1000.0)})
            res.append(st)
    print(json.dumps(res))


def run_metadata():
    batt = subprocess.getoutput("pmset -g batt | head -n 1").strip()
    cpu_brand = subprocess.getoutput("sysctl -n machdep.cpu.brand_string").strip()
    p_cores = subprocess.getoutput("sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo N/A").strip()
    e_cores = subprocess.getoutput("sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo N/A").strip()
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_brand": cpu_brand,
        "physical_cpus": int(subprocess.getoutput("sysctl -n hw.physicalcpu").strip() or MAX_CPUS),
        "logical_cpus": int(subprocess.getoutput("sysctl -n hw.logicalcpu").strip() or MAX_CPUS),
        "p_cores": p_cores,
        "e_cores": e_cores,
        "power_state": batt,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "onnx_bytes": ONNX_PATH.stat().st_size,
        "seed": SEED,
        "warmup": WARMUP,
        "reps": REPS,
        "thread_counts_tested": THREAD_COUNTS,
    }
    (RESULTS / "env_metadata.json").write_text(json.dumps(meta, indent=2))
    (RESULTS / "torch_config.txt").write_text(torch.__config__.show())
    return meta


def run_task2_latency_and_cold(model, Xte):
    print("[Task 2] Single-sample latency + cold-start...")
    torch.set_num_threads(1)
    set_all_seeds(SEED)
    x1 = Xte[:1].contiguous().float()
    b1_ms = time_pt(model, x1, warmup=WARMUP, reps=REPS)
    pd.DataFrame({"iter": np.arange(1, len(b1_ms) + 1), "latency_ms": b1_ms}).to_csv(RESULTS / "latency_b1_raw.csv", index=False)
    st_b1 = stats_dict(b1_ms)
    st_b1["throughput_sps"] = 1.0 / (st_b1["p50_ms"] / 1000.0)
    st_b1["threads"] = 1
    pd.DataFrame([st_b1]).to_csv(RESULTS / "latency_b1_summary.csv", index=False)

    cold_rows = []
    traces = {"PyTorch": [], "ONNX Runtime": []}
    for rt, flag in [("PyTorch", "--worker-cold-pt"), ("ONNX Runtime", "--worker-cold-ort")]:
        for run in range(COLD_RUNS):
            out = subprocess.check_output([sys.executable, __file__, flag], text=True).strip().splitlines()[-1]
            d = json.loads(out)
            traces[rt].append(d["calls_ms"])
            cold_rows.append({
                "runtime": rt,
                "run": run + 1,
                "import_ms": d["import_ms"],
                "load_ms": d["load_ms"],
                "first_call_ms": d["calls_ms"][0],
                "second_call_ms": d["calls_ms"][1],
                "warm_p50_ms": float(np.median(d["calls_ms"][10:])),
                "cold_to_warm_ratio": d["calls_ms"][0] / float(np.median(d["calls_ms"][10:])),
            })
    df_cold = pd.DataFrame(cold_rows)
    df_cold.to_csv(RESULTS / "cold_start.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].hist(b1_ms, bins=22, color="#2E6B9E", alpha=0.82, edgecolor="white")
    for label, val, col in [("p50", st_b1["p50_ms"], "#111111"), ("p95", st_b1["p95_ms"], "#E67E22"), ("p99", st_b1["p99_ms"], "#C0392B")]:
        axes[0].axvline(val, color=col, ls="--", lw=1.8, label=f"{label} = {val:.3f} ms")
    axes[0].set_xlabel("Single-Sample Latency (ms)")
    axes[0].set_ylabel("Count (out of 100 runs)")
    axes[0].set_title("PyTorch B=1 Latency Histogram (1 thread, warm-up 10)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    xs = np.arange(1, 26)
    for rt, col in [("PyTorch", "#2E6B9E"), ("ONNX Runtime", "#27AE60")]:
        arr = np.array(traces[rt])
        med = np.median(arr, axis=0)
        axes[1].plot(xs, med, marker="o", ms=3.5, lw=1.8, color=col, label=f"{rt} (median of {COLD_RUNS} fresh procs)")
        axes[1].fill_between(xs, arr.min(axis=0), arr.max(axis=0), color=col, alpha=0.14)
    axes[1].set_xlabel("Inference Call Index After Process Load (1 = first call)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("Cold-Start vs. Warm Calls (B=1, 1 thread)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "plot_task2_latency_hist_coldstart.png", dpi=150)
    plt.close(fig)
    return st_b1, df_cold


def run_task3_batch_scaling(model, Xte):
    print("[Task 3] Throughput vs. batch size...")
    torch.set_num_threads(1)
    sess = make_ort_session(ONNX_PATH, 1)
    in_name = sess.get_inputs()[0].name
    rows = []
    for b in BATCH_SIZES:
        set_all_seeds(SEED)
        x_pt = Xte[:b].contiguous().float()
        x_np = x_pt.numpy()
        for rt, arr in [("PyTorch", time_pt(model, x_pt)), ("ONNX Runtime", time_ort(sess, in_name, x_np))]:
            st = stats_dict(arr)
            st.update({
                "runtime": rt,
                "batch_size": b,
                "threads": 1,
                "throughput_sps": b / (st["p50_ms"] / 1000.0),
                "per_sample_p50_ms": st["p50_ms"] / b,
            })
            rows.append(st)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "batch_scaling.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for rt, grp in df.groupby("runtime"):
        grp = grp.sort_values("batch_size")
        axes[0].plot(grp.batch_size, grp.throughput_sps, marker="o", lw=1.8, label=rt)
        axes[1].plot(grp.batch_size, grp.p50_ms, marker="o", lw=1.8, label=f"{rt} p50")
        axes[1].fill_between(grp.batch_size, grp.p50_ms, grp.p95_ms, alpha=0.14)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(BATCH_SIZES)
    axes[0].set_xticklabels([str(b) for b in BATCH_SIZES])
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Throughput (samples/s)")
    axes[0].set_title("Throughput vs. Batch Size (1 thread)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(BATCH_SIZES)
    axes[1].set_xticklabels([str(b) for b in BATCH_SIZES])
    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("Batch Latency (ms, shaded to p95)")
    axes[1].set_title("Batch Latency vs. Batch Size (1 thread)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "plot_task3_batch_throughput.png", dpi=150)
    plt.close(fig)
    return df


def run_task4_threads():
    print("[Task 4] CPU thread scaling...")
    rows = []
    for t in THREAD_COUNTS:
        env = os.environ.copy()
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(t)
        out = subprocess.check_output([sys.executable, __file__, "--worker-thread", str(t)], env=env, text=True).strip().splitlines()[-1]
        rows.extend(json.loads(out))
    df = pd.DataFrame(rows)
    speedups = []
    for _, row in df.iterrows():
        t1 = df[(df.runtime == row.runtime) & (df.batch_size == row.batch_size) & (df.threads == 1)].iloc[0]["p50_ms"]
        speedups.append(t1 / row["p50_ms"])
    df["speedup_vs_1t"] = speedups
    df["ideal_speedup"] = df["threads"].astype(float)
    df.to_csv(RESULTS / "thread_scaling.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ideal = np.array(THREAD_COUNTS, dtype=float)
    for ax, b in zip(axes, (1, 128)):
        ax.plot(THREAD_COUNTS, ideal, "k--", lw=1.4, label="Ideal linear speedup")
        sub = df[df.batch_size == b]
        for rt, grp in sub.groupby("runtime"):
            grp = grp.sort_values("threads")
            ax.plot(grp.threads, grp.speedup_vs_1t, marker="o", lw=1.8, label=rt)
        ax.set_xticks(THREAD_COUNTS)
        ax.set_xticklabels([f"{t}" if t != MAX_CPUS else f"{t} (max)" for t in THREAD_COUNTS])
        ax.set_xlabel("CPU Threads")
        ax.set_ylabel("Speedup (T₁ / Tₙ)")
        ax.set_title(f"Thread Scaling vs. Ideal (B={b})")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "plot_task4_thread_scaling.png", dpi=150)
    plt.close(fig)
    return df


def run_task5_roofline(model):
    print("[Task 5] Roofline-style microbenchmarks...")
    torch.set_num_threads(MAX_CPUS)
    set_all_seeds(SEED)
    points = []

    for n in [128, 256, 512, 1024, 2048]:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        c = torch.empty(n, n, dtype=torch.float32)
        inner = 20 if n <= 256 else 1
        for _ in range(WARMUP):
            torch.matmul(a, b, out=c)
        times_s = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                torch.matmul(a, b, out=c)
            t1 = time.perf_counter_ns()
            times_s.append(((t1 - t0) / 1e9) / inner)
        med_s = float(np.median(times_s))
        p95_s = float(np.percentile(times_s, 95))
        flops = 2.0 * (n ** 3)
        bytes_min = 3.0 * 4.0 * (n ** 2)
        points.append({
            "workload": f"Matmul {n}x{n} (FP32, 8t)",
            "kind": "matmul",
            "size": n,
            "threads": MAX_CPUS,
            "median_ms": med_s * 1e3,
            "p95_ms": p95_s * 1e3,
            "flops": flops,
            "bytes_est": bytes_min,
            "ai_flop_per_byte": flops / bytes_min,
            "achieved_gflops": (flops / med_s) / 1e9,
            "achieved_gbps": (bytes_min / med_s) / 1e9,
        })

    for N, tag in [(16_000_000, "Elem-add 16M (DRAM, 192 MB)"), (1_000_000, "Elem-add 1M (Cache-scale, 12 MB)")]:
        a = torch.randn(N, dtype=torch.float32)
        b = torch.randn(N, dtype=torch.float32)
        c = torch.empty_like(a)
        for _ in range(WARMUP):
            torch.add(a, b, out=c)
        reps_add = 50 if N >= 16_000_000 else REPS
        times_s = []
        for _ in range(reps_add):
            t0 = time.perf_counter_ns()
            torch.add(a, b, out=c)
            t1 = time.perf_counter_ns()
            times_s.append((t1 - t0) / 1e9)
        med_s = float(np.median(times_s))
        p95_s = float(np.percentile(times_s, 95))
        flops = float(N)
        bytes_est = 3.0 * 4.0 * float(N)
        points.append({
            "workload": tag,
            "kind": "elem_add",
            "size": N,
            "threads": MAX_CPUS,
            "median_ms": med_s * 1e3,
            "p95_ms": p95_s * 1e3,
            "flops": flops,
            "bytes_est": bytes_est,
            "ai_flop_per_byte": flops / bytes_est,
            "achieved_gflops": (flops / med_s) / 1e9,
            "achieved_gbps": (bytes_est / med_s) / 1e9,
        })

    for b_cnn in (1, 128):
        fl, by = estimate_cnn_flops_bytes(model, b_cnn)
        x_c = torch.randn(b_cnn, 1, 28, 28, dtype=torch.float32)
        ms = time_pt(model, x_c, warmup=WARMUP, reps=REPS)
        med_s = float(np.median(ms)) / 1000.0
        points.append({
            "workload": f"FlexCNN B={b_cnn} (8t, LB bytes)",
            "kind": "cnn",
            "size": b_cnn,
            "threads": MAX_CPUS,
            "median_ms": med_s * 1e3,
            "p95_ms": float(np.percentile(ms, 95)),
            "flops": float(fl),
            "bytes_est": float(by),
            "ai_flop_per_byte": fl / by,
            "achieved_gflops": (fl / med_s) / 1e9,
            "achieved_gbps": (by / med_s) / 1e9,
        })

    df = pd.DataFrame(points)
    ridge_neon = PEAK_NEON_6P_GFLOPS / PEAK_BW_GBPS
    ridge_amx = REF_AMX_M1_GFLOPS / PEAK_BW_GBPS
    df["ridge_neon_6p"] = ridge_neon
    df["class_vs_neon_6p"] = np.where(df["ai_flop_per_byte"] < ridge_neon, "Memory-bound", "Compute-bound")
    df["class_vs_amx_ref"] = np.where(df["ai_flop_per_byte"] < ridge_amx, "Memory-bound", "Compute-bound")
    df.to_csv(RESULTS / "roofline.csv", index=False)

    ai_x = np.logspace(-2, 3, 500)
    roof_neon = np.minimum(PEAK_NEON_6P_GFLOPS, PEAK_BW_GBPS * ai_x)
    roof_amx = np.minimum(REF_AMX_M1_GFLOPS, PEAK_BW_GBPS * ai_x)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.loglog(ai_x, roof_neon, "k-", lw=2.0, label=f"6×P-core NEON ceiling ({PEAK_NEON_6P_GFLOPS:.1f} GFLOP/s, 200 GB/s)")
    ax.loglog(ai_x, roof_amx, "k--", lw=1.3, alpha=0.75, label=f"M1 AMX ref ceiling ({REF_AMX_M1_GFLOPS:.0f} GFLOP/s, Accelerate)")
    ax.axvline(ridge_neon, color="#555555", ls=":", lw=1.0, label=f"NEON ridge ({ridge_neon:.2f} FLOP/B)")
    ax.axvline(ridge_amx, color="#999999", ls=":", lw=1.0, label=f"AMX ridge ({ridge_amx:.2f} FLOP/B)")

    colors = {"matmul": "#2E6B9E", "elem_add": "#E67E22", "cnn": "#27AE60"}
    markers = {"matmul": "o", "elem_add": "s", "cnn": "^"}
    for _, r in df.iterrows():
        ax.scatter(r.ai_flop_per_byte, r.achieved_gflops, s=85, color=colors[r.kind], marker=markers[r.kind], zorder=5)
        ax.annotate(r.workload.replace(" (FP32, 8t)", "").replace(" (8t, LB bytes)", ""),
                    (r.ai_flop_per_byte, r.achieved_gflops), xytext=(6, 5), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax.set_ylabel("Attained Performance (GFLOP/s)")
    ax.set_title("Roofline-Style Plot — Apple M1 Pro (8-core: 6P+2E)")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "plot_task5_roofline.png", dpi=150)
    plt.close(fig)
    return df


def run_task6_codecarbon(base_model, Xtr, ytr, Xte):
    print("[Task 6] CodeCarbon energy & carbon estimation...")
    from codecarbon import OfflineEmissionsTracker

    log_path = RESULTS / "codecarbon_log.txt"
    cc_logger = logging.getLogger("codecarbon")
    cc_logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    cc_logger.addHandler(fh)

    em_file = RESULTS / "codecarbon_emissions.csv"
    em_file.unlink(missing_ok=True)
    torch.set_num_threads(MAX_CPUS)
    set_all_seeds(SEED)

    rows = []

    try:
        train_model = c7.FlexCNN(**base_model.spec)
    except Exception:
        train_model = copy.deepcopy(base_model)
        for m in train_model.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    train_model.train()
    opt = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    n_train = len(Xtr)
    bs_train = 64

    tracker_tr = OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO,
        project_name="lab9_train_1epoch",
        output_dir=str(RESULTS),
        output_file="codecarbon_emissions.csv",
        measure_power_secs=1,
        save_to_file=True,
        log_level="info",
    )
    t0 = time.perf_counter()
    tracker_tr.start()
    perm = torch.randperm(n_train)
    for i in range(0, n_train, bs_train):
        idx = perm[i:i + bs_train]
        xb, yb = Xtr[idx], ytr[idx]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(train_model(xb), yb)
        loss.backward()
        opt.step()
    em_kg = float(tracker_tr.stop() or 0.0)
    dur_tr = time.perf_counter() - t0
    fd = getattr(tracker_tr, "final_emissions_data", None)
    e_kwh = float(getattr(fd, "energy_consumed", float("nan"))) if fd else float("nan")
    rows.append({
        "run": "train_1epoch",
        "samples_total": n_train,
        "passes": 1,
        "duration_s": dur_tr,
        "energy_kwh_total": e_kwh,
        "cpu_energy_kwh": float(getattr(fd, "cpu_energy", float("nan"))) if fd else float("nan"),
        "ram_energy_kwh": float(getattr(fd, "ram_energy", float("nan"))) if fd else float("nan"),
        "cpu_power_w": float(getattr(fd, "cpu_power", float("nan"))) if fd else float("nan"),
        "ram_power_w": float(getattr(fd, "ram_power", float("nan"))) if fd else float("nan"),
        "emissions_g_co2e_total": em_kg * 1000.0,
        "energy_wh_per_1k_samples": (e_kwh * 1000.0) / (n_train / 1000.0),
        "gco2e_per_1k_samples": (em_kg * 1000.0) / (n_train / 1000.0),
        "energy_wh_per_10k_pass": (e_kwh * 1000.0) / (n_train / 10000.0),
        "gco2e_per_10k_pass": (em_kg * 1000.0) / (n_train / 10000.0),
    })

    base_model.eval()
    n_test = len(Xte)
    bs_inf = 128
    t_one0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, n_test, bs_inf):
            _ = base_model(Xte[i:i + bs_inf])
    one_pass_s = time.perf_counter() - t_one0

    tracker_inf = OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO,
        project_name="lab9_inference_window",
        output_dir=str(RESULTS),
        output_file="codecarbon_emissions.csv",
        measure_power_secs=1,
        save_to_file=True,
        log_level="info",
    )
    passes = 0
    t0 = time.perf_counter()
    tracker_inf.start()
    with torch.inference_mode():
        while passes == 0 or (time.perf_counter() - t0) < 12.0:
            for i in range(0, n_test, bs_inf):
                _ = base_model(Xte[i:i + bs_inf])
            passes += 1
    em_kg = float(tracker_inf.stop() or 0.0)
    dur_inf = time.perf_counter() - t0
    samples_inf = passes * n_test
    fd = getattr(tracker_inf, "final_emissions_data", None)
    e_kwh = float(getattr(fd, "energy_consumed", float("nan"))) if fd else float("nan")
    rows.append({
        "run": f"inference_{passes}x10k_window",
        "samples_total": samples_inf,
        "passes": passes,
        "duration_s": dur_inf,
        "energy_kwh_total": e_kwh,
        "cpu_energy_kwh": float(getattr(fd, "cpu_energy", float("nan"))) if fd else float("nan"),
        "ram_energy_kwh": float(getattr(fd, "ram_energy", float("nan"))) if fd else float("nan"),
        "cpu_power_w": float(getattr(fd, "cpu_power", float("nan"))) if fd else float("nan"),
        "ram_power_w": float(getattr(fd, "ram_power", float("nan"))) if fd else float("nan"),
        "emissions_g_co2e_total": em_kg * 1000.0,
        "energy_wh_per_1k_samples": (e_kwh * 1000.0) / (samples_inf / 1000.0),
        "gco2e_per_1k_samples": (em_kg * 1000.0) / (samples_inf / 1000.0),
        "energy_wh_per_10k_pass": (e_kwh * 1000.0) / passes,
        "gco2e_per_10k_pass": (em_kg * 1000.0) / passes,
        "single_pass_wall_s": one_pass_s,
    })

    cc_logger.removeHandler(fh)
    fh.close()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "codecarbon_summary.csv", index=False)
    return df


def run_task7_comparison(model, Xte):
    print("[Task 7] Interleaved PyTorch vs. ONNX Runtime comparison...")
    torch.set_num_threads(1)
    sess = make_ort_session(ONNX_PATH, 1)
    in_name = sess.get_inputs()[0].name

    X2k = Xte[:2000].contiguous().float()
    with torch.inference_mode():
        pt_ref = model(X2k).numpy()
    ort_out = np.concatenate([sess.run(None, {in_name: X2k[i:i + 500].numpy()})[0] for i in range(0, 2000, 500)])
    max_diff_2k = float(np.max(np.abs(pt_ref - ort_out)))
    b1_diff = float(np.max(np.abs(pt_ref[:1] - sess.run(None, {in_name: X2k[:1].numpy()})[0])))
    parity_ok = max(max_diff_2k, b1_diff) < 1e-4

    round_rows = []
    pooled = {}
    for b in (1, 128):
        x_pt = Xte[:b].contiguous().float()
        x_np = x_pt.numpy()
        all_pt, all_ort = [], []
        for r in range(INTERLEAVED_ROUNDS):
            order = ["PT", "ORT"] if r % 2 == 0 else ["ORT", "PT"]
            res_r = {}
            for tag in order:
                gc.collect()
                if tag == "PT":
                    arr = time_pt(model, x_pt, warmup=WARMUP, reps=REPS)
                    all_pt.append(arr)
                else:
                    arr = time_ort(sess, in_name, x_np, warmup=WARMUP, reps=REPS)
                    all_ort.append(arr)
                res_r[tag] = stats_dict(arr)
            round_rows.append({
                "batch_size": b,
                "round": r + 1,
                "order": "->".join(order),
                "pt_p50_ms": res_r["PT"]["p50_ms"],
                "pt_p95_ms": res_r["PT"]["p95_ms"],
                "pt_iqr_ms": res_r["PT"]["iqr_ms"],
                "ort_p50_ms": res_r["ORT"]["p50_ms"],
                "ort_p95_ms": res_r["ORT"]["p95_ms"],
                "ort_iqr_ms": res_r["ORT"]["iqr_ms"],
                "diff_pt_minus_ort_ms": res_r["PT"]["p50_ms"] - res_r["ORT"]["p50_ms"],
                "speedup_pt_over_ort": res_r["PT"]["p50_ms"] / res_r["ORT"]["p50_ms"],
            })
        pooled[b] = (np.concatenate(all_pt), np.concatenate(all_ort))

    df_rounds = pd.DataFrame(round_rows)
    df_rounds.to_csv(RESULTS / "comparison_interleaved.csv", index=False)

    summary = {
        "protocol": {"threads": 1, "warmup": WARMUP, "reps_per_round": REPS, "rounds": INTERLEAVED_ROUNDS, "seed": SEED},
        "parity": {"max_abs_diff_2k": max_diff_2k, "max_abs_diff_b1": b1_diff, "passed_1e_4": parity_ok},
        "batches": {},
    }
    for b in (1, 128):
        sub = df_rounds[df_rounds.batch_size == b]
        pt_all, ort_all = pooled[b]
        pt_st, ort_st = stats_dict(pt_all), stats_dict(ort_all)
        diffs = sub["diff_pt_minus_ort_ms"].values
        med_diff = float(np.median(diffs))
        ci_lo, ci_hi = bootstrap_ci(diffs, np.median)
        sp_med = float(np.median(sub["speedup_pt_over_ort"].values))
        sp_lo, sp_hi = bootstrap_ci(sub["speedup_pt_over_ort"].values, np.median)
        pooled_iqr = max(pt_st["iqr_ms"], ort_st["iqr_ms"])
        pooled_std = float(np.sqrt((pt_st["std_ms"] ** 2 + ort_st["std_ms"] ** 2) / 2.0))
        round_std = float(diffs.std(ddof=1))
        summary["batches"][f"B{b}"] = {
            "pt_pooled": pt_st,
            "ort_pooled": ort_st,
            "median_diff_pt_minus_ort_ms": med_diff,
            "paired_diff_95ci_ms": [ci_lo, ci_hi],
            "median_speedup_pt_over_ort": sp_med,
            "speedup_95ci": [sp_lo, sp_hi],
            "round_diff_std_ms": round_std,
            "within_run_max_iqr_ms": pooled_iqr,
            "within_run_pooled_std_ms": pooled_std,
            "cliffs_delta_pt_vs_ort": cliffs_delta(pt_all, ort_all),
            "exceeds_within_run_iqr": bool(abs(med_diff) > pooled_iqr),
            "exceeds_within_run_std": bool(abs(med_diff) > pooled_std),
            "paired_95ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
        }
    (RESULTS / "comparison_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sub1 = df_rounds[df_rounds.batch_size == 1]
    axes[0].plot(sub1["round"], sub1["pt_p50_ms"], marker="o", lw=1.8, label="PyTorch p50")
    axes[0].plot(sub1["round"], sub1["ort_p50_ms"], marker="s", lw=1.8, label="ONNX Runtime p50")
    axes[0].set_xticks(sub1["round"])
    axes[0].set_xlabel("Interleaved Round (alternating order)")
    axes[0].set_ylabel("Median Latency (ms)")
    axes[0].set_title("B=1 Interleaved Comparison (1 thread)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    b1_pt, b1_ort = pooled[1]
    axes[1].boxplot([b1_pt, b1_ort], labels=["PyTorch (n=1000)", "ONNX Runtime (n=1000)"], showfliers=False)
    axes[1].set_ylabel("Single-Sample Latency (ms)")
    axes[1].set_title("B=1 Pooled Distribution (outliers hidden)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "plot_task7_pt_vs_ort.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    if len(sys.argv) >= 2:
        if sys.argv[1] == "--worker-cold-pt":
            worker_cold_pt()
            return
        if sys.argv[1] == "--worker-cold-ort":
            worker_cold_ort()
            return
        if sys.argv[1] == "--worker-thread":
            worker_thread(sys.argv[2])
            return

    meta = run_metadata()
    data = c7.load_fashion()
    Xtr, ytr, Xte, yte, tr_src = get_train_test(data)
    model = c7.load_model("baseline").eval()

    st_b1, df_cold = run_task2_latency_and_cold(model, Xte)
    df_batch = run_task3_batch_scaling(model, Xte)
    df_thr = run_task4_threads()
    df_roof = run_task5_roofline(model)
    df_cc = run_task6_codecarbon(model, Xtr, ytr, Xte)
    comp = run_task7_comparison(model, Xte)

    print("\n================ LAB 9 SUMMARY ================")
    print("META:", json.dumps(meta))
    print("TRAIN_SOURCE:", tr_src, "shape:", tuple(Xtr.shape), "TEST_SHAPE:", tuple(Xte.shape))
    print("MODEL_SPEC:", getattr(model, "spec", "N/A"))
    print("\n--- TASK 2: B=1 LATENCY (PyTorch, 1t) ---")
    print(json.dumps(st_b1))
    print("\n--- TASK 2: COLD START (median across 5 fresh procs) ---")
    print(df_cold.groupby("runtime")[["import_ms", "load_ms", "first_call_ms", "second_call_ms", "warm_p50_ms", "cold_to_warm_ratio"]].median().round(4).to_string())
    print("\n--- TASK 3: BATCH SCALING ---")
    print(df_batch[["runtime", "batch_size", "p50_ms", "p95_ms", "throughput_sps", "per_sample_p50_ms"]].round(4).to_string(index=False))
    print("\n--- TASK 4: THREAD SCALING ---")
    print(df_thr[["runtime", "batch_size", "threads", "p50_ms", "throughput_sps", "speedup_vs_1t"]].round(4).to_string(index=False))
    print("\n--- TASK 5: ROOFLINE ---")
    print(df_roof[["workload", "median_ms", "ai_flop_per_byte", "achieved_gflops", "achieved_gbps", "class_vs_neon_6p", "class_vs_amx_ref"]].round(4).to_string(index=False))
    print("\n--- TASK 6: CODECARBON ---")
    print(df_cc.round(8).to_string(index=False))
    print("\n--- TASK 6: CODECARBON BACKEND LOG EXCERPTS ---")
    for line in (RESULTS / "codecarbon_log.txt").read_text().splitlines():
        if any(k in line.lower() for k in ("energy", "power", "tdp", "ram", "cpu", "carbon", "intensity", "pol", "mode", "backend", "psutil", "powermetrics", "region", "country", "pue", "warning", "error")):
            print(line[:180])
    print("\n--- TASK 7: PYTORCH vs ONNX RUNTIME ---")
    print(json.dumps(comp, indent=2))
    print("\n--- BLAS / TORCH CONFIG KEY LINES ---")
    for line in (RESULTS / "torch_config.txt").read_text().splitlines():
        if any(k in line.upper() for k in ("BLAS", "ACCELERATE", "OPENMP", "MKL", "NEON", "ARM", "BUILD", "LAPACK", "THREAD")):
            print(line.strip()[:160])
    print("================ END SUMMARY ================")


if __name__ == "__main__":
    main()
