"""Lab 8, task 4: export to ONNX, check that ONNX Runtime reproduces PyTorch within 1e-4, measure ONNX Runtime latency.
Exported with a dynamic batch dimension; validated on 2,000 test images and also on the whole test set (accuracy)."""
import csv
import os
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort

from q_common import MODELS, ONNX_DIR, RESULTS, c7, latency_ms, load_fashion, load_model, logits_of, set_seed, torch, check_inputs

check_inputs()
set_seed(42)
data = load_fashion()
Xte, yte = data["Xte"], data["yte"]
TOL = 1e-4


def export_onnx(model, path):
    """Legacy TorchScript-based exporter first (no extra dependency); fall back to the new torch.export-based exporter
    (needs the `onnxscript` package) if it is unavailable. LAB8_ONNX_DYNAMO=1 forces the new exporter."""
    x = torch.randn(2, 1, 28, 28)
    if os.environ.get("LAB8_ONNX_DYNAMO") != "1":
        try:
            torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["logits"], opset_version=17,
                              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
            return "TorchScript-based exporter (dynamo=False), opset 17"
        except Exception as exc:
            print(f"legacy exporter failed ({type(exc).__name__}: {str(exc)[:100]}), trying the new exporter")
    torch.onnx.export(model, (x,), str(path), input_names=["input"], output_names=["logits"], opset_version=18,
                      dynamic_shapes=({0: torch.export.Dim("batch")},), dynamo=True)
    return "torch.export-based exporter (dynamo=True), opset 18"


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1            # same single thread as the PyTorch measurements
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_latency(sess, batch, repeats, warmup=20):
    x = np.random.randn(batch, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); sess.run(None, {"input": x}); ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


rows = []
for label, name in MODELS:
    model = load_model(name)
    path = ONNX_DIR / f"{name}.onnx"
    for stale in (path, path.with_name(path.name + ".data")):      # the new exporter writes weights to a separate .data file
        stale.unlink(missing_ok=True)
    exporter = export_onnx(model, path)
    onnx_bytes = path.stat().st_size + (path.with_name(path.name + ".data").stat().st_size if path.with_name(path.name + ".data").exists() else 0)
    onnx.checker.check_model(onnx.load(str(path)))
    sess = session(path)
    X = Xte[:2000]
    ref = logits_of(model, X).numpy()
    out = np.concatenate([sess.run(None, {"input": X[i:i + 500].numpy()})[0] for i in range(0, len(X), 500)])
    diff = float(np.abs(ref - out).max())
    out1 = sess.run(None, {"input": X[:1].numpy()})[0]                # batch 1 through the same session (dynamic batch axis)
    diff1 = float(np.abs(ref[:1] - out1).max())
    assert max(diff, diff1) < TOL, f"{label}: ONNX Runtime output differs from PyTorch by {max(diff, diff1):.2e} (limit {TOL})"
    full = np.concatenate([sess.run(None, {"input": Xte[i:i + 1000].numpy()})[0] for i in range(0, len(Xte), 1000)])
    acc_ort = float((full.argmax(1) == yte.numpy()).mean())
    rows.append(dict(model=label, exporter=exporter, onnx_size_bytes=onnx_bytes, max_abs_logit_diff=f"{diff:.2e}", batch1_diff=f"{diff1:.2e}",
                     argmax_agreement=float((ref.argmax(1) == out.argmax(1)).mean()), ort_test_acc=round(acc_ort, 4),
                     ort_latency_b1_ms=round(ort_latency(sess, 1, 300), 4), ort_latency_b128_ms=round(ort_latency(sess, 128, 30), 3),
                     torch_latency_b1_ms=round(latency_ms(model, 1, repeats=300)[0], 4), torch_latency_b128_ms=round(latency_ms(model, 128, repeats=30)[0], 3),
                     onnxruntime_version=ort.__version__, onnx_version=onnx.__version__))
    print(rows[-1], flush=True)
with open(RESULTS / "onnx_validation.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"all ONNX models match PyTorch within {TOL}")
