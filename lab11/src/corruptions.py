import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import datasets

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "lab07" / "src"))
from common import FlexCNN, MEAN, STD, set_seed

GAUSS_SIGMAS = [0.0, 0.05, 0.1, 0.2]
BLUR_RADII = [0.0, 1.0, 2.0]
BRIGHT_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]
SEED = 42


def load_fashion_test_u8():
    data_root = REPO_ROOT / "data"
    download = not (data_root / "FashionMNIST" / "raw").exists()
    te = datasets.FashionMNIST(str(data_root), train=False, download=download)
    return te.data.numpy().copy(), te.targets.clone()


def apply_gaussian_noise(x_u8, sigma, seed=SEED):
    x01 = x_u8.astype(np.float32) / 255.0
    if sigma == 0.0:
        return x01
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=x01.shape).astype(np.float32)
    return np.clip(x01 + noise, 0.0, 1.0)


def apply_gaussian_blur(x_u8, radius):
    if radius == 0.0:
        return x_u8.astype(np.float32) / 255.0
    out = np.empty_like(x_u8, dtype=np.float32)
    filt = ImageFilter.GaussianBlur(radius=radius)
    for i in range(len(x_u8)):
        im = Image.fromarray(x_u8[i], mode="L").filter(filt)
        out[i] = np.asarray(im, dtype=np.float32) / 255.0
    return out


def apply_brightness(x_u8, factor):
    if factor == 1.0:
        return x_u8.astype(np.float32) / 255.0
    out = np.empty_like(x_u8, dtype=np.float32)
    for i in range(len(x_u8)):
        im = ImageEnhance.Brightness(Image.fromarray(x_u8[i], mode="L")).enhance(factor)
        out[i] = np.asarray(im, dtype=np.float32) / 255.0
    return out


@torch.inference_mode()
def eval_x01(model, x01_np, y_true, bs=512):
    model.eval()
    x_norm = torch.from_numpy((x01_np - MEAN) / STD).unsqueeze(1)
    correct = 0
    for i in range(0, len(y_true), bs):
        preds = model(x_norm[i:i + bs]).argmax(dim=1)
        correct += int((preds == y_true[i:i + bs]).sum().item())
    return correct / len(y_true)


def make_plot(res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), sharey=True)
    specs = [
        ("gaussian_noise", "Gaussian Noise", "sigma", "#2563eb"),
        ("gaussian_blur", "Gaussian Blur", "radius (px)", "#ea580c"),
        ("brightness", "Brightness Factor", "factor", "#16a34a"),
    ]
    for ax, (key, title, xlabel, color) in zip(axes, specs):
        items = res["corruptions"][key]
        xs = [it["severity"] for it in items]
        ys = [it["accuracy"] * 100.0 for it in items]
        ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=6, color=color)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Test Accuracy (%)")
    fig.suptitle("Fashion-MNIST FlexCNN Robustness Under Corruptions (n=10,000)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    set_seed(SEED)
    ckpt_path = REPO_ROOT / "lab07" / "results" / "checkpoints" / "baseline.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = FlexCNN(**ck["spec"])
    model.load_state_dict(ck["state"])
    model.eval()

    x_u8, y_true = load_fashion_test_u8()
    clean_acc = eval_x01(model, x_u8.astype(np.float32) / 255.0, y_true)
    print(f"[INFO] Loaded {ckpt_path.name} | clean test acc = {clean_acc*100:.2f}%", flush=True)

    corruptions = {"gaussian_noise": [], "gaussian_blur": [], "brightness": []}
    for s in GAUSS_SIGMAS:
        acc = eval_x01(model, apply_gaussian_noise(x_u8, s, seed=SEED), y_true)
        corruptions["gaussian_noise"].append({"severity": s, "accuracy": round(acc, 4), "drop_pp": round((acc - clean_acc) * 100.0, 2)})
        print(f"  noise sigma={s:<4} -> acc={acc*100:.2f}% ({(acc-clean_acc)*100:+.2f} pp)", flush=True)
    for r in BLUR_RADII:
        acc = eval_x01(model, apply_gaussian_blur(x_u8, r), y_true)
        corruptions["gaussian_blur"].append({"severity": r, "accuracy": round(acc, 4), "drop_pp": round((acc - clean_acc) * 100.0, 2)})
        print(f"  blur radius={r:<3} -> acc={acc*100:.2f}% ({(acc-clean_acc)*100:+.2f} pp)", flush=True)
    for f in BRIGHT_FACTORS:
        acc = eval_x01(model, apply_brightness(x_u8, f), y_true)
        corruptions["brightness"].append({"severity": f, "accuracy": round(acc, 4), "drop_pp": round((acc - clean_acc) * 100.0, 2)})
        print(f"  bright factor={f:<4} -> acc={acc*100:.2f}% ({(acc-clean_acc)*100:+.2f} pp)", flush=True)

    out = {
        "model": str(ckpt_path.relative_to(REPO_ROOT)),
        "dataset": "Fashion-MNIST test (n=10000)",
        "seed": SEED,
        "clean_accuracy": round(clean_acc, 4),
        "corruptions": corruptions,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "corruption_metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    make_plot(out, RESULTS_DIR / "corruption_curves.png")
    print(f"[SUCCESS] Saved corruption_metrics.json & corruption_curves.png ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
