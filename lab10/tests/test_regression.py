import numpy as np

from lab10.app.config import FIXTURE_PATH, MODEL_PATH
from lab10.app.inference import ModelService
from lab10.app.preprocessing import normalize_uint8

# Lab 8 baseline accuracy (0.9241) - 0.02 = 0.9041
REGRESSION_THRESHOLD = 0.9041


def test_regression_accuracy_fixed_1000():
    data = np.load(FIXTURE_PATH)
    images, labels = data["images_uint8"], data["labels"]
    assert len(images) == 1000

    svc = ModelService(MODEL_PATH, threads=1)
    correct = 0
    for img, y in zip(images, labels):
        probs = svc.predict_probs(normalize_uint8(img))[0]
        assert np.all(np.isfinite(probs))
        assert abs(float(probs.sum()) - 1.0) < 1e-5
        correct += int(int(probs.argmax()) == int(y))

    acc = correct / len(labels)
    assert acc >= REGRESSION_THRESHOLD, (
        f"Regression test failed: accuracy={acc:.4f} < threshold={REGRESSION_THRESHOLD:.4f}"
    )
