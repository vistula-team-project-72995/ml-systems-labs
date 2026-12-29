import json
import random
from pathlib import Path
import numpy as np
from locust import HttpUser, constant, task

LAB10_DIR = Path(__file__).resolve().parent
IMAGES = np.load(LAB10_DIR / "data_fixture" / "test_1000.npz")["images_uint8"][:200]
META = json.loads((LAB10_DIR / "model" / "metadata.json").read_text(encoding="utf-8"))
MEAN, STD = float(META["mean"]), float(META["std"])

PAYLOADS = [
    json.dumps({"image": (((img.astype(np.float32) / 255.0) - MEAN) / STD).tolist()}).encode("utf-8")
    for img in IMAGES
]


class InferenceUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict", data=random.choice(PAYLOADS), headers={"Content-Type": "application/json"}, name="/predict")
