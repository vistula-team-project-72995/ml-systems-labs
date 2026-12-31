import importlib.metadata as md
import platform
import sys
from pathlib import Path

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
    "torch", "torchvision", "torchinfo", "thop", "onnx", "onnxruntime",
    "mlflow", "memory-profiler", "psutil", "codecarbon", "fastapi", "uvicorn",
    "pytest", "httpx", "locust", "requests", "pyarrow", "joblib", "tqdm",
    "pydantic",
]

lines = [f"python=={sys.version.split()[0]} ({platform.platform()})"]
for name in PACKAGES:
    try:
        lines.append(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        lines.append(f"{name}: NOT INSTALLED")

out = Path(__file__).resolve().parent.parent / "results" / "versions.txt"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
