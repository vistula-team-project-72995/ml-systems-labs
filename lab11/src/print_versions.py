import importlib.metadata as md
import platform
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "results" / "versions.txt"
out.parent.mkdir(parents=True, exist_ok=True)
pkgs = [
    "torch", "torchvision", "numpy", "pandas", "matplotlib",
    "scikit-learn", "scipy", "pillow", "onnx", "onnxruntime",
]
lines = [f"python=={platform.python_version()}", f"platform=={platform.platform()}"]
for p in pkgs:
    try:
        lines.append(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        lines.append(f"{p}==NOT_INSTALLED")
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
