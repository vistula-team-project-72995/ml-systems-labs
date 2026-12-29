import importlib.metadata as md, platform, sys
pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
        "torch", "torchvision", "torchinfo", "thop", "onnx", "onnxruntime",
        "mlflow", "memory-profiler", "psutil", "codecarbon", "fastapi",
        "uvicorn", "pytest", "httpx", "locust", "requests", "pyarrow",
        "joblib", "tqdm"]
print(f"python=={sys.version.split()[0]} ({platform.platform()})")
for p in pkgs:
    try:
        print(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p}==NOT_INSTALLED")
