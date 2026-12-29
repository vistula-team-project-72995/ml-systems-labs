from pathlib import Path

LAB10_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = LAB10_DIR / "model"
MODEL_PATH = MODEL_DIR / "baseline.onnx"
METADATA_PATH = MODEL_DIR / "metadata.json"
TRAIN_REF_PATH = MODEL_DIR / "train_reference.json"
FIXTURE_PATH = LAB10_DIR / "data_fixture" / "test_1000.npz"
DEFAULT_LOG_PATH = LAB10_DIR / "logs" / "requests.jsonl"

MODEL_VERSION = "flexcnn-baseline-onnx-v1"
IMAGE_H, IMAGE_W = 28, 28
MEAN, STD = 0.2860, 0.3530

# Exact normalized bounds: [0/255 - MEAN]/STD = -0.8102, [1.0 - MEAN]/STD = 2.0227
EXACT_NORM_MIN = (0.0 - MEAN) / STD
EXACT_NORM_MAX = (1.0 - MEAN) / STD
# Small tolerance for JSON float rounding while still rejecting unnormalized [0, 255] or extreme inputs
NORM_MIN = -0.85
NORM_MAX = 2.05

LAB8_ACCURACY = 0.9241
REGRESSION_THRESHOLD = LAB8_ACCURACY - 0.02  # 0.9041

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
