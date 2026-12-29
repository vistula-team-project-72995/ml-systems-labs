import json
import threading
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


class RequestLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")

    def log(
        self,
        input_hash: str,
        prediction: int,
        predicted_label: str,
        confidence: float,
        latency_ms: float,
        tensor: np.ndarray,
    ) -> None:
        flat = tensor.ravel()
        p10, p50, p90 = np.quantile(flat, [0.10, 0.50, 0.90])
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": input_hash,
            "prediction": int(prediction),
            "predicted_label": predicted_label,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
            "input_mean": round(float(flat.mean()), 6),
            "input_std": round(float(flat.std()), 6),
            "input_p10": round(float(p10), 6),
            "input_p50": round(float(p50), 6),
            "input_p90": round(float(p90), 6),
        }
        line = json.dumps(record) + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()
