"""Shared code for Lab 8: quantization-friendly model, quantization helpers, size/memory estimates.
The FlexCNN model family, data loading, latency measurement and checkpoints come from Lab 7 (lab07/src/common.py)."""
import copy
import io
import os
import platform
import sys
import warnings
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("LAB8_SMOKE") == "1"
if SMOKE:
    os.environ["LAB7_SMOKE"] = "1"              # use Lab 7's synthetic smoke data and checkpoints
# torch.ao.quantization is deprecated in recent PyTorch (still working); keep the output readable
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*quantiz.*")
warnings.filterwarnings("ignore", message=".*reduce_range.*")
sys.path.insert(0, str(LAB_DIR.parent / "lab07" / "src"))

import torch
import torch.nn as nn
import torch.ao.quantization as tq

import common as c7                              # Lab 7 helpers (FlexCNN, load_fashion, latency_ms, accuracy, ...)
from common import FlexCNN, accuracy, latency_ms, load_fashion, load_model, logits_of, set_seed

RESULTS = LAB_DIR / "results" / ("_smoke" if SMOKE else "")
RESULTS.mkdir(parents=True, exist_ok=True)
ONNX_DIR = RESULTS / "onnx"
ONNX_DIR.mkdir(parents=True, exist_ok=True)
# the three Lab 7 models that are combined with quantization
MODELS = [("baseline", "baseline"), ("pruned (structured 50%)", "structured_50"), ("distilled student", "student_kd_s42")]
BUDGETS = {   # exact budgets of Lab 1: (max latency ms, max model size bytes)
    "Cloud": (100.0, 500e6), "Edge": (50.0, 50e6), "Mobile": (20.0, 10e6), "TinyML": (10.0, 100e3)}


def check_inputs():
    missing = [n for _, n in MODELS if not (c7.CKPT / f"{n}.pt").exists()]
    if missing:
        raise SystemExit(f"Missing Lab 7 checkpoints {missing} in {c7.CKPT}. Run lab07 first (bash lab07/run_all.sh).")


def pick_engine():
    """Quantization backend: qnnpack on Apple Silicon / ARM, fbgemm (or x86) on Intel/AMD. LAB8_ENGINE overrides."""
    sup = torch.backends.quantized.supported_engines
    if os.environ.get("LAB8_ENGINE"):
        return os.environ["LAB8_ENGINE"]
    if platform.machine().lower() in ("arm64", "aarch64") and "qnnpack" in sup:
        return "qnnpack"
    for e in ("fbgemm", "x86", "onednn", "qnnpack"):
        if e in sup:
            return e
    raise SystemExit(f"no quantization backend available: {sup}")


def set_engine():
    e = pick_engine()
    torch.backends.quantized.engine = e
    return e


# ------------------------------------------------------------------------ quantizable model
class QFlexCNN(nn.Module):
    """Same network as FlexCNN, rewritten with modules (instead of functional calls) and Quant/DeQuant stubs so that
    eager-mode static quantization can fuse conv+ReLU and insert observers. Dropout is omitted (identity at inference)."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=768, dropout=0.0, num_classes=10):
        super().__init__()
        self.quant, self.dequant = tq.QuantStub(), tq.DeQuantStub()
        self.conv1, self.conv2, self.conv3 = nn.Conv2d(1, c1, 3, padding=1), nn.Conv2d(c1, c2, 3, padding=1), nn.Conv2d(c2, c3, 3, padding=1)
        self.relu1, self.relu2, self.relu3, self.relu4 = nn.ReLU(), nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc1, self.fc2 = nn.Linear(c3 * 9, hidden), nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        x = self.pool(self.relu3(self.conv3(x)))
        x = self.relu4(self.fc1(torch.flatten(x, 1)))
        return self.dequant(self.fc2(x))


def to_quantizable(model):
    q = QFlexCNN(**model.spec).eval()
    q.load_state_dict(model.state_dict())
    x = torch.randn(8, 1, 28, 28)
    assert (q(x) - model.eval()(x)).abs().max().item() < 1e-5, "QFlexCNN differs from FlexCNN"
    return q


def dynamic_quantize(model):
    """Post-training dynamic quantization: Linear weights int8, activations quantized on the fly.
    (PyTorch has no dynamic quantization for convolutions, so conv layers stay float32.)"""
    return tq.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib_x, engine=None):
    """Post-training static quantization (eager mode): fuse conv+ReLU, insert observers, run the calibration images
    through the float model to record activation ranges, then convert weights and activations to int8."""
    engine = engine or torch.backends.quantized.engine
    q = to_quantizable(model)
    q = tq.fuse_modules(q, [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]])
    q.qconfig = tq.get_default_qconfig(engine)
    prepared = tq.prepare(q)
    with torch.no_grad():
        for i in range(0, len(calib_x), 50):
            prepared(calib_x[i:i + 50])
    return tq.convert(prepared)


def state_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def ideal_int8_bytes(spec):
    """Payload of a fully int8 model: 1 byte per weight + 4 bytes per bias (kept in float32/int32), no file format overhead."""
    c1, c2, c3, h = spec["c1"], spec["c2"], spec["c3"], spec["hidden"]
    w = c1 * 9 + c2 * c1 * 9 + c3 * c2 * 9 + c3 * 9 * h + h * 10
    b = c1 + c2 + c3 + h + 10
    return w + 4 * b


def peak_activation_bytes_int8(spec):
    """Largest (input + output) activation pair of any layer, int8, batch 1: the working RAM an MCU would need."""
    c1, c2, c3, h = spec["c1"], spec["c2"], spec["c3"], spec["hidden"]
    pairs = [1 * 28 * 28 + c1 * 28 * 28, c1 * 14 * 14 + c2 * 14 * 14, c2 * 7 * 7 + c3 * 7 * 7, c3 * 9 + h, h + 10]
    return max(pairs)
