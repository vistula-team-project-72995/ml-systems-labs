import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from lab10.app.config import FIXTURE_PATH, LAB10_DIR, TRAIN_REF_PATH
from lab10.app.main import app
from lab10.app.preprocessing import normalize_uint8
from lab10.monitoring.drift import evaluate_drift

LOGS_DIR, RESULTS_DIR = LAB10_DIR / "logs", LAB10_DIR / "results"
REQ_LOG, ALERT_LOG = LOGS_DIR / "requests.jsonl", LOGS_DIR / "drift_alerts.jsonl"


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for p in (REQ_LOG, ALERT_LOG):
        if p.exists():
            p.unlink()

    ref = json.loads(TRAIN_REF_PATH.read_text(encoding="utf-8"))
    ref_means = np.asarray(ref["mean_values"], dtype=np.float64)
    ref_stds = np.asarray(ref["std_values"], dtype=np.float64)
    mean_edges = np.asarray(ref["mean_bin_edges"], dtype=np.float64)
    std_edges = np.asarray(ref["std_bin_edges"], dtype=np.float64)

    data = np.load(FIXTURE_PATH)
    imgs, labels = data["images_uint8"], data["labels"]
    normal_imgs, normal_labels = imgs[:300], labels[:300]
    shifted_imgs = np.clip(imgs[300:600].astype(np.int16) + 40, 0, 255).astype(np.uint8)
    drift_labels = labels[300:600]

    os.environ["REQUEST_LOG_PATH"] = str(REQ_LOG)
    normal_correct = drift_correct = 0
    with TestClient(app) as client:
        for img, y in zip(normal_imgs, normal_labels):
            r = client.post("/predict", json={"image": normalize_uint8(img)[0, 0].tolist()})
            assert r.status_code == 200
            normal_correct += int(r.json()["predicted_class"] == int(y))
        for img, y in zip(shifted_imgs, drift_labels):
            r = client.post("/predict", json={"image": normalize_uint8(img)[0, 0].tolist()})
            assert r.status_code == 200
            drift_correct += int(r.json()["predicted_class"] == int(y))

    records = [json.loads(line) for line in REQ_LOG.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 600
    rows, alerts = [], []
    for name, win, acc in [("normal_test", records[:300], normal_correct / 300.0), ("shifted_brightness_plus40", records[300:600], drift_correct / 300.0)]:
        cur_means = np.asarray([r["input_mean"] for r in win], dtype=np.float64)
        cur_stds = np.asarray([r["input_std"] for r in win], dtype=np.float64)
        res_m = evaluate_drift(ref_means, cur_means, mean_edges, alpha=0.01, psi_threshold=0.2)
        res_s = evaluate_drift(ref_stds, cur_stds, std_edges, alpha=0.01, psi_threshold=0.2)
        conf_mean = float(np.mean([r["confidence"] for r in win]))
        lat_p50 = float(np.median([r["latency_ms"] for r in win]))
        alert = res_m["alert"] or res_s["alert"]
        row = {
            "window": name, "n_requests": len(win), "accuracy": round(acc, 4),
            "avg_confidence": round(conf_mean, 4), "logged_latency_p50_ms": round(lat_p50, 4),
            "mean_ks_stat": round(res_m["ks_stat"], 4), "mean_ks_pvalue": f"{res_m['ks_pvalue']:.3e}",
            "mean_psi": round(res_m["psi"], 4), "std_ks_pvalue": f"{res_s['ks_pvalue']:.3e}",
            "std_psi": round(res_s["psi"], 4), "alert": alert,
            "alert_reasons": "; ".join(res_m["reasons"] + res_s["reasons"]) if alert else "none",
        }
        rows.append(row)
        alerts.append({
            "checked_at": datetime.now(timezone.utc).isoformat(), "window": name, "alert": alert,
            "feature_mean": res_m, "feature_std": res_s, "accuracy_on_window": round(acc, 4),
            "action": "ALERT: increment consecutive drift-day counter (retrain at 3 days or acc drop >5%)" if alert else "OK: no action",
        })
        print(f"[{name}] acc={acc:.4f} conf={conf_mean:.4f} mean_KS={res_m['ks_stat']:.4f} (p={res_m['ks_pvalue']:.3e}) mean_PSI={res_m['psi']:.4f} alert={alert}")

    ALERT_LOG.write_text("\n".join(json.dumps(a) for a in alerts) + "\n", encoding="utf-8")
    csv_path = RESULTS_DIR / "drift_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.hist(ref_means, bins=30, density=True, alpha=0.45, label="Train ref (n=2000)")
    ax1.hist([r["input_mean"] for r in records[:300]], bins=25, density=True, alpha=0.45, label="Normal test (n=300)")
    ax1.hist([r["input_mean"] for r in records[300:600]], bins=25, density=True, alpha=0.55, label="Shifted +40 (n=300)")
    ax1.set_xlabel("Per-image normalized pixel mean"); ax1.set_ylabel("Density")
    ax1.set_title("Input Distribution Shift"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.25)

    psi_vals = [rows[0]["mean_psi"], rows[1]["mean_psi"]]
    bars = ax2.bar(["Normal test", "Shifted (+40)"], psi_vals, color=["tab:green" if v <= 0.2 else "tab:red" for v in psi_vals], width=0.5)
    ax2.axhline(0.2, color="black", linestyle="--", label="Alert threshold (PSI = 0.2)")
    for b, v in zip(bars, psi_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(psi_vals) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("PSI (image mean)"); ax2.set_title("Population Stability Index vs Alert Threshold")
    ax2.legend(fontsize=8); ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plot_drift.png", dpi=150)
    plt.close(fig)
    print(f"Saved {REQ_LOG}, {ALERT_LOG}, {csv_path}, plot_drift.png")


if __name__ == "__main__":
    main()
