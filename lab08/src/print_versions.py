"""Print the Python version and the version of every pinned library (lab manual requirement)."""
import platform
import sys
from importlib import metadata

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn", "torch",
    "torchvision", "torchinfo", "thop", "onnx", "onnxruntime", "mlflow",
    "memory-profiler", "psutil", "pyyaml", "onnxscript", "codecarbon", "fastapi", "uvicorn", "pytest",
    "httpx", "locust", "requests", "pyarrow", "joblib", "tqdm",
]


def main() -> None:
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Platform    : {platform.platform()}")
    print(f"Processor   : {platform.processor() or platform.machine()}")
    for name in PACKAGES:
        try:
            print(f"{name:<12}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"{name:<12}: NOT INSTALLED")
    try:
        import os
        import torch
        print(f"torch threads: {torch.get_num_threads()} | CPU count: {os.cpu_count()} | CUDA: {torch.cuda.is_available()}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
