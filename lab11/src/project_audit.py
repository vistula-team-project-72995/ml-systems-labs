import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torchvision import models, transforms

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PROJ_DIR = REPO_ROOT / "project"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42

GAUSS_SIGMAS = [0.0, 0.05, 0.1, 0.2]
BLUR_RADII = [0.0, 1.0, 2.0]
BRIGHT_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]
JPEG_QUALITIES = [100, 50, 20, 10]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_mobilenetv2(num_classes: int) -> nn.Module:
    m = models.mobilenet_v2(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, num_classes))
    return m


def make_eval_tf():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def apply_noise(im: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma == 0.0:
        return im
    arr = np.asarray(im, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="RGB")


def apply_blur(im: Image.Image, radius: float) -> Image.Image:
    if radius == 0.0:
        return im
    return im.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_brightness(im: Image.Image, factor: float) -> Image.Image:
    if factor == 1.0:
        return im
    return ImageEnhance.Brightness(im).enhance(factor)


def apply_jpeg(im: Image.Image, quality: int) -> Image.Image:
    if quality >= 100:
        return im
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def image_stats(im: Image.Image) -> dict:
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    hsv_s = np.asarray(im.convert("HSV"), dtype=np.float32)[:, :, 1] / 255.0
    return {
        "mean_brightness": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "sharpness_lapvar": float(lap.var()),
        "mean_saturation": float(hsv_s.mean()),
    }


@torch.no_grad()
def predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device, corrupt_fn=None):
    y_true, y_pred, probs_all, ids_all = [], [], [], []
    by_fold = {}
    for it in items:
        by_fold.setdefault(it["fold"], []).append(it)
    for f in sorted(by_fold.keys()):
        m = models_by_fold[f]
        m.eval()
        xs, ys, ids = [], [], []
        for it in by_fold[f]:
            im = images_cache[it["id"]]
            if corrupt_fn is not None:
                im = corrupt_fn(im, it["id"])
            xs.append(eval_tf(im))
            ys.append(it["label"])
            ids.append(it["id"])
        probs = F.softmax(m(torch.stack(xs).to(device)), dim=1).cpu().numpy()
        y_true.extend(ys)
        y_pred.extend(probs.argmax(axis=1).tolist())
        probs_all.extend(probs.tolist())
        ids_all.extend(ids)
    order = np.argsort(ids_all)
    y_true = [y_true[i] for i in order]
    y_pred = [y_pred[i] for i in order]
    probs_all = [probs_all[i] for i in order]
    ids_all = [ids_all[i] for i in order]
    return {
        "ids": ids_all,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_all,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def eval_onnx_items(onnx_path: Path, items, images_cache, eval_tf, corrupt_fn=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    y_true, y_pred = [], []
    for it in items:
        im = images_cache[it["id"]]
        if corrupt_fn is not None:
            im = corrupt_fn(im, it["id"])
        x = eval_tf(im).unsqueeze(0).numpy().astype(np.float32)
        logits = sess.run(None, {inp: x})[0][0]
        y_true.append(it["label"])
        y_pred.append(int(np.argmax(logits)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def slice_report(pred_res, items_by_id, stats_by_id, classes):
    rows = []
    for iid, yt, yp, p in zip(pred_res["ids"], pred_res["y_true"], pred_res["y_pred"], pred_res["probs"]):
        it = items_by_id[iid]
        st = stats_by_id[iid]
        rows.append({
            "id": iid,
            "fold": it["fold"],
            "true_class": classes[yt],
            "pred_class": classes[yp],
            "correct": int(yt == yp),
            "pred_conf": float(max(p)),
            "mean_brightness": st["mean_brightness"],
            "contrast_std": st["contrast_std"],
            "sharpness_lapvar": st["sharpness_lapvar"],
            "mean_saturation": st["mean_saturation"],
        })
    df = pd.DataFrame(rows)

    prec, rec, f1, sup = precision_recall_fscore_support(
        pred_res["y_true"], pred_res["y_pred"], labels=list(range(len(classes))), zero_division=0
    )
    per_class = []
    for i, c in enumerate(classes):
        sub = df[df["true_class"] == c]
        per_class.append({
            "class": c,
            "support": int(sup[i]),
            "errors": int((sub["correct"] == 0).sum()),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
        })

    cm = confusion_matrix(pred_res["y_true"], pred_res["y_pred"], labels=list(range(len(classes))))

    label_names = {0: "low", 1: "mid", 2: "high"}
    slices = {}
    for col in ["mean_brightness", "contrast_std", "sharpness_lapvar", "mean_saturation"]:
        codes = pd.qcut(df[col], q=3, labels=False, duplicates="drop")
        s_list = []
        for k in sorted(codes.unique()):
            sub = df[codes == k]
            s_list.append({
                "bin": label_names.get(int(k), f"bin{int(k)}"),
                "range": [round(float(sub[col].min()), 4), round(float(sub[col].max()), 4)],
                "count": int(len(sub)),
                "accuracy": round(float(sub["correct"].mean()), 4),
                "errors": int((sub["correct"] == 0).sum()),
            })
        slices[col] = s_list

    fold_slices = []
    for f in sorted(df["fold"].unique()):
        sub = df[df["fold"] == f]
        fold_slices.append({
            "fold": int(f),
            "count": int(len(sub)),
            "accuracy": round(float(sub["correct"].mean()), 4),
            "errors": int((sub["correct"] == 0).sum()),
        })

    errs = df[df["correct"] == 0]
    return {
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "image_slices": slices,
        "fold_slices": fold_slices,
        "n_errors": int(len(errs)),
        "high_conf_errors_ge_080": int((errs["pred_conf"] >= 0.80).sum()) if len(errs) else 0,
        "mean_error_conf": round(float(errs["pred_conf"].mean()), 4) if len(errs) else 0.0,
        "mean_correct_conf": round(float(df[df["correct"] == 1]["pred_conf"].mean()), 4),
    }


def make_audit_plot(corrupt_res, slice_res, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    specs = [
        ("gaussian_noise", "Gaussian Noise", "sigma", "#2563eb"),
        ("gaussian_blur", "Gaussian Blur", "radius (px)", "#ea580c"),
        ("brightness", "Brightness Factor", "factor", "#16a34a"),
        ("jpeg", "JPEG Quality", "quality", "#9333ea"),
    ]
    for idx, (key, title, xlabel, color) in enumerate(specs):
        ax = axes[idx // 3, idx % 3]
        pts = corrupt_res[key]
        xs = [p["severity"] for p in pts]
        ax.plot(xs, [p["accuracy"] * 100.0 for p in pts], marker="o", linewidth=2.0, color=color, label="Accuracy")
        ax.plot(xs, [p["macro_f1"] * 100.0 for p in pts], marker="s", linewidth=1.8, linestyle="--", color="#334155", label="Macro-F1")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.4)
        if key == "jpeg":
            ax.invert_xaxis()
        ax.legend(fontsize=7.5)
        if idx % 3 == 0:
            ax.set_ylabel("Score (%)")

    ax_cls = axes[1, 1]
    c_names = [r["class"] for r in slice_res["per_class"]]
    c_rec = [r["recall"] * 100.0 for r in slice_res["per_class"]]
    c_sup = [r["support"] for r in slice_res["per_class"]]
    bars = ax_cls.bar(c_names, c_rec, color=["#2563eb", "#dc2626", "#f59e0b", "#ea580c", "#16a34a"])
    for b, r, s in zip(bars, c_rec, c_sup):
        ax_cls.text(b.get_x() + b.get_width() / 2, r + 1.5, f"{r:.1f}%\n(n={s})", ha="center", fontsize=7.5)
    ax_cls.set_title("Per-Class OOF Recall")
    ax_cls.set_ylim(0, 114)
    ax_cls.set_ylabel("Recall (%)")
    ax_cls.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_sl = axes[1, 2]
    b_accs = [r["accuracy"] * 100.0 for r in slice_res["image_slices"]["mean_brightness"]]
    s_accs = [r["accuracy"] * 100.0 for r in slice_res["image_slices"]["sharpness_lapvar"]]
    x = np.arange(len(b_accs))
    w = 0.36
    ax_sl.bar(x - w / 2, b_accs, w, color="#16a34a", label="Brightness")
    ax_sl.bar(x + w / 2, s_accs[:len(x)], w, color="#ea580c", label="Sharpness")
    ax_sl.set_xticks(x)
    ax_sl.set_xticklabels([r["bin"] for r in slice_res["image_slices"]["mean_brightness"]])
    ax_sl.set_title("OOF Accuracy by Image Tertile")
    ax_sl.set_ylim(0, 108)
    ax_sl.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_sl.legend(fontsize=8)

    fig.suptitle("Baseline Project MobileNetV2 (+KD, OOF n=318) Corruption & Error-Slice Audit", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    device = get_device()
    splits = json.loads((PROJ_DIR / "splits" / "splits.json").read_text())
    classes = splits["classes"]
    num_classes = len(classes)
    n_folds = splits["n_folds"]
    items = splits["items"]
    items_by_id = {it["id"]: it for it in items}
    raw_dir = PROJ_DIR / "data" / "raw"
    eval_tf = make_eval_tf()

    images_cache, stats_by_id = {}, {}
    for it in items:
        with Image.open(raw_dir / it["rel_path"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").copy()
        images_cache[it["id"]] = rgb
        stats_by_id[it["id"]] = image_stats(rgb)

    models_by_fold = {}
    for f in range(n_folds):
        ckpt = PROJ_DIR / "models" / f"student_kd_f{f}_s42.pt"
        m = build_mobilenetv2(num_classes).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        models_by_fold[f] = m

    print(f"[INFO] Auditing 5-fold OOF MobileNetV2 (+KD, seed=42) on device={device} (n={len(items)})", flush=True)
    clean = predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device)
    print(f"  clean OOF: acc={clean['accuracy']*100:.2f}% macro_f1={clean['macro_f1']*100:.2f}%", flush=True)

    corruptions = {"gaussian_noise": [], "gaussian_blur": [], "brightness": [], "jpeg": []}
    for s in GAUSS_SIGMAS:
        r = predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device,
                           lambda im, iid, s=s: apply_noise(im, s, SEED + iid))
        corruptions["gaussian_noise"].append({
            "severity": s, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
        print(f"  noise sigma={s:<4} -> acc={r['accuracy']*100:.2f}% f1={r['macro_f1']*100:.2f}%", flush=True)
    for rad in BLUR_RADII:
        r = predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device,
                           lambda im, iid, rad=rad: apply_blur(im, rad))
        corruptions["gaussian_blur"].append({
            "severity": rad, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
        print(f"  blur  radius={rad:<3} -> acc={r['accuracy']*100:.2f}% f1={r['macro_f1']*100:.2f}%", flush=True)
    for fac in BRIGHT_FACTORS:
        r = predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device,
                           lambda im, iid, fac=fac: apply_brightness(im, fac))
        corruptions["brightness"].append({
            "severity": fac, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
        print(f"  bright factor={fac:<4} -> acc={r['accuracy']*100:.2f}% f1={r['macro_f1']*100:.2f}%", flush=True)
    for q in JPEG_QUALITIES:
        r = predict_oof_pt(models_by_fold, items, images_cache, eval_tf, device,
                           lambda im, iid, q=q: apply_jpeg(im, q))
        corruptions["jpeg"].append({
            "severity": q, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
        print(f"  jpeg  quality={q:<3} -> acc={r['accuracy']*100:.2f}% f1={r['macro_f1']*100:.2f}%", flush=True)

    slices = slice_report(clean, items_by_id, stats_by_id, classes)
    print("\n=== Per-class OOF metrics (baseline student_kd s42) ===", flush=True)
    for row in slices["per_class"]:
        print(f"  {row['class']:<10} sup={row['support']:<3} err={row['errors']:<2} P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f}", flush=True)
    print(f"  Confusion matrix ({classes}):", slices["confusion_matrix"], flush=True)
    print(f"  High-conf errors (>=0.80): {slices['high_conf_errors_ge_080']}/{slices['n_errors']} | mean_err_conf={slices['mean_error_conf']:.4f} | mean_ok_conf={slices['mean_correct_conf']:.4f}", flush=True)
    print("\n=== Image-stat tertile slices ===", flush=True)
    for col, rows in slices["image_slices"].items():
        print(f"  {col}: " + " | ".join([f"{r['bin']}={r['accuracy']*100:.1f}% (err {r['errors']}/{r['count']}, {r['range']})" for r in rows]), flush=True)
    print("\n=== Fold slices ===", flush=True)
    print("  " + " | ".join([f"f{r['fold']}={r['accuracy']*100:.1f}% ({r['errors']}/{r['count']})" for r in slices["fold_slices"]]), flush=True)

    onnx_files = sorted((PROJ_DIR / "models").glob("*.onnx"))
    onnx_audit = {}
    print("\n=== Project ONNX files ===", [p.name for p in onnx_files], flush=True)
    int8_candidates = [p for p in onnx_files if "int8" in p.name.lower()]
    if int8_candidates:
        onnx_p = int8_candidates[0]
        f0_items = [it for it in items if it["fold"] == 0]
        o_clean = eval_onnx_items(onnx_p, f0_items, images_cache, eval_tf)
        o_noise = eval_onnx_items(onnx_p, f0_items, images_cache, eval_tf, lambda im, iid: apply_noise(im, 0.1, SEED + iid))
        o_blur = eval_onnx_items(onnx_p, f0_items, images_cache, eval_tf, lambda im, iid: apply_blur(im, 2.0))
        o_dark = eval_onnx_items(onnx_p, f0_items, images_cache, eval_tf, lambda im, iid: apply_brightness(im, 0.5))
        o_jpeg = eval_onnx_items(onnx_p, f0_items, images_cache, eval_tf, lambda im, iid: apply_jpeg(im, 10))
        onnx_audit = {
            "onnx_file": onnx_p.name,
            "size_mb": round(onnx_p.stat().st_size / (1024 * 1024), 3),
            "fold0_clean_acc": round(o_clean["accuracy"], 4),
            "fold0_clean_f1": round(o_clean["macro_f1"], 4),
            "fold0_noise_0.1": round(o_noise["accuracy"], 4),
            "fold0_blur_2.0": round(o_blur["accuracy"], 4),
            "fold0_bright_0.5": round(o_dark["accuracy"], 4),
            "fold0_jpeg_10": round(o_jpeg["accuracy"], 4),
        }
        print(f"  {onnx_p.name} ({onnx_audit['size_mb']} MB) fold_0: clean={o_clean['accuracy']*100:.2f}% (f1={o_clean['macro_f1']*100:.2f}%) | noise0.1={o_noise['accuracy']*100:.2f}% | blur2={o_blur['accuracy']*100:.2f}% | dark0.5={o_dark['accuracy']*100:.2f}% | jpeg10={o_jpeg['accuracy']*100:.2f}%", flush=True)

    out = {
        "model": "project/models/student_kd_f{0..4}_s42.pt (OOF n=318)",
        "classes": classes,
        "clean": {"accuracy": round(clean["accuracy"], 4), "macro_f1": round(clean["macro_f1"], 4)},
        "corruptions": corruptions,
        "slices": slices,
        "onnx_fold0_spotcheck": onnx_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "project_audit_before.json").write_text(json.dumps(out, indent=2) + "\n")
    make_audit_plot(corruptions, slices, RESULTS_DIR / "project_audit_before.png")
    print(f"[SUCCESS] Saved project_audit_before.json & project_audit_before.png ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
