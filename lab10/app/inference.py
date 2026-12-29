import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

from lab10.app.config import MODEL_PATH, MODEL_VERSION
from lab10.app.preprocessing import softmax


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH, threads: int | None = None):
        self.model_path = Path(model_path)
        self.threads = threads if threads is not None else int(os.getenv("ORT_THREADS", "1"))
        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = list(self.session.get_providers())
        self.model_version = MODEL_VERSION
        # Single warmup call so arena allocation does not distort first request latency
        self.session.run([self.output_name], {self.input_name: np.zeros((1, 1, 28, 28), dtype=np.float32)})
        self.load_time_ms = (time.perf_counter() - t0) * 1e3

    def predict_probs(self, tensor: np.ndarray) -> np.ndarray:
        """Run ONNX inference on (N, 1, 28, 28) float32 tensor and return (N, 10) probabilities."""
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return softmax(logits)
