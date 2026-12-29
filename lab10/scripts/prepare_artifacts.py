import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from torchvision import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from lab10.app.config import (
    CLASS_NAMES, EXACT_NORM_MAX, EXACT_NORM_MIN, FIXTURE_PATH, LAB10_DIR,
    LAB8_ACCURACY, MEAN, METADATA_PATH, MODEL_PATH, MODEL_VERSION,
    REGRESSION_THRESHOLD, STD, TRAIN_REF_PATH,
)
from lab10.app.preprocessing import normalize_uint8, softmax


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_indices(labels: np.ndarray, per_class: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.where(labels == c)[0], size=per_class, replace=False) for c in range(10)]
    all_idx = np.concatenate(idx)
    rng.shuffle(all_idx)
    return all_idx


def main():
    src_onnx = REPO_ROOT / "lab08" / "results" / "onnx" / "baseline.onnx"
    assert src_onnx.exists(), f"Missing {src_onnx}"
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_onnx, MODEL_PATH)

    tr = datasets.FashionMNIST(str(REPO_ROOT / "data"), train=True, download=True)
    te = datasets.FashionMNIST(str(REPO_ROOT / "data"), train=False, download=True)
    te_imgs, te_labels = te.data.numpy(), te.targets.numpy()
    tr_imgs, tr_labels = tr.data.numpy(), tr.targets.numpy()

    te_idx = stratified_indices(te_labels, per_class=100, seed=42)
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE_PATH, images_uint8=te_imgs[te_idx].astype(np.uint8), labels=te_labels[te_idx].astype(np.int64), source_indices=te_idx.astype(np.int64))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    te_norm_all = (((te_imgs.astype(np.float32) / 255.0) - MEAN) / STD)[:, None, :, :]
    preds_all = np.concatenate([sess.run([out_name], {in_name: te_norm_all[i : i + 500]})[0].argmax(axis=1) for i in range(0, len(te_norm_all), 500)])
    acc_10k = float((preds_all == te_labels).mean())
    acc_1k = float((preds_all[te_idx] == te_labels[te_idx]).mean())

    tr_idx = stratified_indices(tr_labels, per_class=200, seed=42)
    tr_norm = ((tr_imgs[tr_idx].astype(np.float32) / 255.0) - MEAN) / STD
    ref_means, ref_stds = tr_norm.mean(axis=(1, 2)), tr_norm.std(axis=(1, 2))
    ref_logits = np.concatenate([sess.run([out_name], {in_name: tr_norm[i : i + 500, None, :, :]})[0] for i in range(0, len(tr_norm), 500)])
    ref_probs = softmax(ref_logits)

    mean_edges = np.unique(np.quantile(ref_means, np.linspace(0.0, 1.0, 11)))
    mean_edges[0], mean_edges[-1] = -1e9, 1e9
    std_edges = np.unique(np.quantile(ref_stds, np.linspace(0.0, 1.0, 11)))
    std_edges[0], std_edges[-1] = -1e9, 1e9

    TRAIN_REF_PATH.write_text(json.dumps({
        "sample_size": int(len(tr_idx)), "seed": 42,
        "mean_values": [round(float(v), 6) for v in ref_means],
        "std_values": [round(float(v), 6) for v in ref_stds],
        "mean_bin_edges": [float(v) for v in mean_edges],
        "std_bin_edges": [float(v) for v in std_edges],
        "ref_confidence_mean": round(float(ref_probs.max(axis=1).mean()), 6),
        "ref_pred_hist": np.bincount(ref_probs.argmax(axis=1), minlength=10).tolist(),
    }), encoding="utf-8")

    METADATA_PATH.write_text(json.dumps({
        "model_name": MODEL_PATH.name, "model_version": MODEL_VERSION,
        "source_artifact": "lab08/results/onnx/baseline.onnx",
        "size_bytes": MODEL_PATH.stat().st_size, "sha256": sha256_file(MODEL_PATH),
        "opset": 17, "parameters": 985866,
        "input_name": in_name, "input_shape": ["batch", 1, 28, 28], "input_dtype": "float32",
        "output_name": out_name, "output_shape": ["batch", 10],
        "mean": MEAN, "std": STD,
        "exact_norm_min": round(EXACT_NORM_MIN, 6), "exact_norm_max": round(EXACT_NORM_MAX, 6),
        "lab8_test_acc_10k": LAB8_ACCURACY, "verified_onnx_acc_10k": round(acc_10k, 6),
        "verified_onnx_acc_1k_fixture": round(acc_1k, 6),
        "regression_threshold": round(REGRESSION_THRESHOLD, 6), "classes": CLASS_NAMES,
    }, indent=2), encoding="utf-8")

    pkgs = ["fastapi", "uvicorn", "pydantic", "pytest", "httpx", "locust", "scipy", "numpy", "pandas", "torch", "torchvision", "onnx", "onnxruntime"]
    lines = [f"python=={sys.version.split()[0]} ({platform.platform()})"]
    for p in pkgs:
        try: lines.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError: lines.append(f"{p}==NOT_INSTALLED")
    ver_path = LAB10_DIR / "results" / "versions.txt"
    ver_path.parent.mkdir(parents=True, exist_ok=True)
    ver_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert normalize_uint8(te_imgs[te_idx[0]]).shape == (1, 1, 28, 28)
    print(f"Copied model: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.3f} MB)")
    print(f"Fixture: {FIXTURE_PATH} ({FIXTURE_PATH.stat().st_size / 1e3:.1f} KB)")
    print(f"ONNX acc (10k): {acc_10k:.4f} | (fixed 1k): {acc_1k:.4f} | threshold: {REGRESSION_THRESHOLD:.4f}")


if __name__ == "__main__":
    main()
