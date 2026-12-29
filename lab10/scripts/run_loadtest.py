import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB10_DIR = REPO_ROOT / "lab10"
RESULTS_DIR = LAB10_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_health(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("FastAPI server failed to become healthy within timeout.")


def parse_locust_stats(stats_csv: Path) -> dict:
    with stats_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("Name") == "/predict":
                reqs = int(row.get("Request Count", 0) or 0)
                fails = int(row.get("Failure Count", 0) or 0)
                return {
                    "requests": reqs, "failures": fails,
                    "failure_rate_pct": round(100.0 * fails / reqs, 3) if reqs else 0.0,
                    "rps": round(float(row.get("Requests/s") or 0.0), 2),
                    "avg_ms": round(float(row.get("Average Response Time") or 0.0), 3),
                    "p50_ms": round(float(row.get("50%") or row.get("Median Response Time") or 0.0), 3),
                    "p95_ms": round(float(row.get("95%") or 0.0), 3),
                    "p99_ms": round(float(row.get("99%") or 0.0), 3),
                    "max_ms": round(float(row.get("Max Response Time") or 0.0), 3),
                }
    raise RuntimeError(f"No /predict row found in {stats_csv}")


def main():
    tmp_log = RESULTS_DIR / "loadtest_requests.jsonl"
    if tmp_log.exists():
        tmp_log.unlink()

    env = os.environ.copy()
    env.update({"REQUEST_LOG_PATH": str(tmp_log), "ORT_THREADS": "1", "PYTHONPATH": str(REPO_ROOT)})
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "lab10.app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "error"],
        cwd=str(REPO_ROOT), env=env,
    )
    rows = []
    try:
        wait_for_health("http://127.0.0.1:8000/health")
        img0 = np.load(LAB10_DIR / "data_fixture" / "test_1000.npz")["images_uint8"][0]
        warm = {"image": (((img0.astype(np.float32) / 255.0) - 0.2860) / 0.3530).tolist()}
        for _ in range(10):
            httpx.post("http://127.0.0.1:8000/predict", json=warm, timeout=5.0)

        for users in [1, 10, 50, 100]:
            spawn = min(users, 50)
            prefix = RESULTS_DIR / f"locust_u{users}"
            stats_csv = Path(f"{prefix}_stats.csv")
            if stats_csv.exists():
                stats_csv.unlink()
            print(f"Running Locust: users={users}, spawn_rate={spawn}, duration=20s ...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "locust", "-f", str(LAB10_DIR / "locustfile.py"), "--headless",
                 "--host", "http://127.0.0.1:8000", "-u", str(users), "-r", str(spawn), "-t", "20s",
                 "--only-summary", "--csv", str(prefix)],
                cwd=str(REPO_ROOT), check=False,
            )
            if not stats_csv.exists():
                raise RuntimeError(f"Locust did not produce {stats_csv}")
            stats = parse_locust_stats(stats_csv)
            stats["concurrency"] = users
            rows.append(stats)
            print(f"  -> u={users}: p50={stats['p50_ms']}ms p95={stats['p95_ms']}ms p99={stats['p99_ms']}ms RPS={stats['rps']} fails={stats['failures']}", flush=True)
    finally:
        server.terminate()
        try: server.wait(timeout=5)
        except subprocess.TimeoutExpired: server.kill()

    logged_lines = sum(1 for _ in tmp_log.open(encoding="utf-8")) if tmp_log.exists() else 0
    if tmp_log.exists():
        tmp_log.unlink()

    cols = ["concurrency", "requests", "failures", "failure_rate_pct", "rps", "avg_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"]
    summary_csv = RESULTS_DIR / "loadtest_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    x = [r["concurrency"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for key, marker, lbl in [("p50_ms", "o", "Online p50"), ("p95_ms", "s", "Online p95"), ("p99_ms", "^", "Online p99")]:
        ax1.plot(x, [r[key] for r in rows], marker=marker, label=lbl)
    ax1.axhline(0.3084, color="tab:green", linestyle="--", label="Lab 9 offline ORT B=1 (0.31 ms)")
    ax1.set_xscale("log"); ax1.set_yscale("log"); ax1.set_xticks(x); ax1.set_xticklabels([str(u) for u in x])
    ax1.set_xlabel("Concurrent users (Locust)"); ax1.set_ylabel("Latency (ms, log scale)")
    ax1.set_title("Online Latency vs Concurrency"); ax1.grid(True, which="both", alpha=0.3); ax1.legend(fontsize=8)

    ax2.plot(x, [r["rps"] for r in rows], marker="o", color="tab:purple")
    ax2.set_xscale("log"); ax2.set_xticks(x); ax2.set_xticklabels([str(u) for u in x])
    ax2.set_xlabel("Concurrent users (Locust)"); ax2.set_ylabel("Throughput (req/s)")
    ax2.set_title("Throughput vs Concurrency"); ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plot_loadtest.png", dpi=150)
    plt.close(fig)
    print(f"Saved {summary_csv} and plot_loadtest.png (logged {logged_lines} lines).")


if __name__ == "__main__":
    main()
