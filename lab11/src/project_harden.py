import io
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PROJ_DIR = REPO_ROOT / "project"

sys.path.insert(0, str(PROJ_DIR / "src"))
from export_quantize_bench import (
    CALIB_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    benchmark_onnx_cpu,
    build_mobilenetv2,
    build_resnet50,
    export_onnx,
    file_size_bytes,
    make_cpu_session,
    make_eval_tf,
    quantize_model_static,
    select_stratified_calib,
)

sys.path.insert(0, str(SCRIPT_DIR))
from project_audit import (
    BLUR_RADII,
    BRIGHT_FACTORS,
    GAUSS_SIGMAS,
    JPEG_QUALITIES,
    apply_blur,
    apply_brightness,
    apply_jpeg,
    apply_noise,
    get_device,
    image_stats,
    slice_report,
)

SEED = 42
HARDEN_EPOCHS = 14
BATCH_SIZE = 32
KD_TEMP = 4.0
KD_ALPHA = 0.5
LABEL_SMOOTHING = 0.05
CLASS_WEIGHT_POW = 0.65
BACKBONE_LR = 1.5e-4
HEAD_LR = 6e-4
WEIGHT_DECAY = 1e-2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_random_corruption(im: Image.Image) -> Image.Image:
    r = random.random()
    if r < 0.35:
        return im
    if r < 0.70:
        sigma = random.uniform(0.03, 0.22)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        out = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB")
    if r < 0.88:
        rad = random.uniform(0.5, 2.0)
        return im.filter(ImageFilter.GaussianBlur(radius=rad))
    q = random.randint(10, 50)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class DualViewHardeningDataset(Dataset):
    def __init__(self, items, images_cache):
        self.items = items
        self.images_cache = images_cache
        self.geom = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
        ])
        self.color = transforms.ColorJitter(
            brightness=0.45, contrast=0.30, saturation=0.35, hue=0.04
        )
        self.to_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        base = self.geom(self.images_cache[it["id"]])
        clean_t = self.to_norm(base)
        corrupted = apply_random_corruption(self.color(base))
        aug_t = self.to_norm(corrupted)
        return clean_t, aug_t, it["label"]


def compute_class_weights(labels, num_classes, power, device):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = (len(labels) / (num_classes * np.maximum(counts, 1.0))) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def harden_one_fold(f, tr_items, images_cache, num_classes, device):
    seed_everything(SEED + f * 10)
    student = build_mobilenetv2(num_classes).to(device)
    student.load_state_dict(
        torch.load(PROJ_DIR / "models" / f"student_kd_f{f}_s42.pt", map_location=device, weights_only=True)
    )
    teacher = build_resnet50(num_classes).to(device)
    teacher.load_state_dict(
        torch.load(PROJ_DIR / "models" / f"teacher_resnet50_f{f}.pt", map_location=device, weights_only=True)
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    head_params = list(student.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in student.parameters() if id(p) not in head_ids]

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": head_params, "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HARDEN_EPOCHS, eta_min=1e-6)

    tr_labels = [it["label"] for it in tr_items]
    cw = compute_class_weights(tr_labels, num_classes, CLASS_WEIGHT_POW, device)
    ce_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTHING)
    loader = DataLoader(DualViewHardeningDataset(tr_items, images_cache), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    student.train()
    last_loss = 0.0
    for _ in range(HARDEN_EPOCHS):
        tot, steps = 0.0, 0
        for x_clean, x_aug, y in loader:
            x_clean = x_clean.to(device)
            x_aug = x_aug.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits_s = student(x_aug)
            ce = ce_fn(logits_s, y)
            with torch.no_grad():
                logits_t = teacher(x_clean)
            log_p_s = F.log_softmax(logits_s / KD_TEMP, dim=1)
            p_t = F.softmax(logits_t / KD_TEMP, dim=1)
            kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (KD_TEMP * KD_TEMP)
            loss = (1.0 - KD_ALPHA) * ce + KD_ALPHA * kd
            loss.backward()
            opt.step()
            tot += float(loss.item())
            steps += 1
        sched.step()
        last_loss = tot / max(steps, 1)

    student.eval().cpu()
    return student, last_loss


def eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf, corrupt_fn=None):
    y_true, y_pred, probs_all, ids_all = [], [], [], []
    for it in items:
        sess, inp = sessions_by_fold[it["fold"]]
        im = images_cache[it["id"]]
        if corrupt_fn is not None:
            im = corrupt_fn(im, it["id"])
        x = eval_tf(im).unsqueeze(0).numpy().astype(np.float32)
        logits = sess.run(None, {inp: x})[0][0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        y_true.append(it["label"])
        y_pred.append(int(np.argmax(probs)))
        probs_all.append(probs.tolist())
        ids_all.append(it["id"])
    return {
        "ids": ids_all,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_all,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def eval_suite_onnx(sessions_by_fold, items, images_cache, eval_tf, items_by_id, stats_by_id, classes, tag):
    clean = eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf)
    corruptions = {"gaussian_noise": [], "gaussian_blur": [], "brightness": [], "jpeg": []}
    for s in GAUSS_SIGMAS:
        r = eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf,
                          lambda im, iid, s=s: apply_noise(im, s, SEED + iid))
        corruptions["gaussian_noise"].append({
            "severity": s, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
    for rad in BLUR_RADII:
        r = eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf,
                          lambda im, iid, rad=rad: apply_blur(im, rad))
        corruptions["gaussian_blur"].append({
            "severity": rad, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
    for fac in BRIGHT_FACTORS:
        r = eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf,
                          lambda im, iid, fac=fac: apply_brightness(im, fac))
        corruptions["brightness"].append({
            "severity": fac, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
    for q in JPEG_QUALITIES:
        r = eval_oof_onnx(sessions_by_fold, items, images_cache, eval_tf,
                          lambda im, iid, q=q: apply_jpeg(im, q))
        corruptions["jpeg"].append({
            "severity": q, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "acc_drop_pp": round((r["accuracy"] - clean["accuracy"]) * 100.0, 2),
        })
    slices = slice_report(clean, items_by_id, stats_by_id, classes)
    print(f"\n=== [{tag}] OOF INT8 summary (n={len(items)}) ===", flush=True)
    print(f"  clean: acc={clean['accuracy']*100:.2f}% f1={clean['macro_f1']*100:.2f}% | errs={slices['n_errors']} | hi-conf(>=0.8)={slices['high_conf_errors_ge_080']} | err_conf={slices['mean_error_conf']:.4f}", flush=True)
    print("  noise :", [(x["severity"], round(x["accuracy"] * 100, 2), round(x["macro_f1"] * 100, 2)) for x in corruptions["gaussian_noise"]], flush=True)
    print("  blur  :", [(x["severity"], round(x["accuracy"] * 100, 2), round(x["macro_f1"] * 100, 2)) for x in corruptions["gaussian_blur"]], flush=True)
    print("  bright:", [(x["severity"], round(x["accuracy"] * 100, 2), round(x["macro_f1"] * 100, 2)) for x in corruptions["brightness"]], flush=True)
    print("  jpeg  :", [(x["severity"], round(x["accuracy"] * 100, 2), round(x["macro_f1"] * 100, 2)) for x in corruptions["jpeg"]], flush=True)
    for row in slices["per_class"]:
        print(f"    {row['class']:<9} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} err={row['errors']}/{row['support']}", flush=True)
    print(f"    CM ({classes}): {slices['confusion_matrix']}", flush=True)
    for col in ["mean_brightness", "contrast_std", "sharpness_lapvar", "mean_saturation"]:
        print(f"    {col}: " + " | ".join([f"{r['bin']}={r['accuracy']*100:.1f}% ({r['errors']}/{r['count']})" for r in slices["image_slices"][col]]), flush=True)
    return {"clean": {"accuracy": round(clean["accuracy"], 4), "macro_f1": round(clean["macro_f1"], 4)}, "corruptions": corruptions, "slices": slices}


def make_comparison_plot(before, after, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    specs = [
        ("gaussian_noise", "Gaussian Noise", "sigma"),
        ("gaussian_blur", "Gaussian Blur", "radius (px)"),
        ("brightness", "Brightness Factor", "factor"),
        ("jpeg", "JPEG Quality", "quality"),
    ]
    for idx, (key, title, xlabel) in enumerate(specs):
        ax = axes[idx // 3, idx % 3]
        bp = before["corruptions"][key]
        ap = after["corruptions"][key]
        xs = [p["severity"] for p in bp]
        ax.plot(xs, [p["accuracy"] * 100.0 for p in bp], marker="o", linewidth=2.0, color="#dc2626", label="Baseline INT8")
        ax.plot(xs, [p["accuracy"] * 100.0 for p in ap], marker="s", linewidth=2.0, color="#16a34a", label="Hardened INT8")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        ax.set_ylim(65, 98)
        if key == "jpeg":
            ax.invert_xaxis()
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5)
        if idx % 3 == 0:
            ax.set_ylabel("OOF Accuracy (%)")

    ax_cls = axes[1, 1]
    c_names = [r["class"] for r in before["slices"]["per_class"]]
    x = np.arange(len(c_names))
    w = 0.36
    ax_cls.bar(x - w / 2, [r["recall"] * 100.0 for r in before["slices"]["per_class"]], w, color="#dc2626", label="Baseline INT8")
    ax_cls.bar(x + w / 2, [r["recall"] * 100.0 for r in after["slices"]["per_class"]], w, color="#16a34a", label="Hardened INT8")
    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels(c_names, fontsize=8.5)
    ax_cls.set_ylim(50, 105)
    ax_cls.set_ylabel("Recall (%)")
    ax_cls.set_title("Per-Class OOF Recall")
    ax_cls.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_cls.legend(fontsize=7.5)

    ax_sl = axes[1, 2]
    labels = ["Dark\n(low)", "Low\nSat.", "High\nSharp.", "Clean\nF1", "Noise\n0.2"]
    b_vals = [
        before["slices"]["image_slices"]["mean_brightness"][0]["accuracy"] * 100.0,
        before["slices"]["image_slices"]["mean_saturation"][0]["accuracy"] * 100.0,
        before["slices"]["image_slices"]["sharpness_lapvar"][-1]["accuracy"] * 100.0,
        before["clean"]["macro_f1"] * 100.0,
        before["corruptions"]["gaussian_noise"][-1]["accuracy"] * 100.0,
    ]
    a_vals = [
        after["slices"]["image_slices"]["mean_brightness"][0]["accuracy"] * 100.0,
        after["slices"]["image_slices"]["mean_saturation"][0]["accuracy"] * 100.0,
        after["slices"]["image_slices"]["sharpness_lapvar"][-1]["accuracy"] * 100.0,
        after["clean"]["macro_f1"] * 100.0,
        after["corruptions"]["gaussian_noise"][-1]["accuracy"] * 100.0,
    ]
    x2 = np.arange(len(labels))
    ax_sl.bar(x2 - w / 2, b_vals, w, color="#dc2626", label="Baseline INT8")
    ax_sl.bar(x2 + w / 2, a_vals, w, color="#16a34a", label="Hardened INT8")
    ax_sl.set_xticks(x2)
    ax_sl.set_xticklabels(labels, fontsize=8)
    ax_sl.set_ylim(60, 102)
    ax_sl.set_title("Weakest Slices & Stress Tests")
    ax_sl.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_sl.legend(fontsize=7.5)

    fig.suptitle("Task 5 Hardening: Baseline vs. Hardened MobileNetV2 INT8 (5-Fold OOF, n=318)", fontsize=12)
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

    images_cache, stats_by_id, tensor_cache = {}, {}, {}
    for it in items:
        with Image.open(raw_dir / it["rel_path"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").copy()
        images_cache[it["id"]] = rgb
        stats_by_id[it["id"]] = image_stats(rgb)
        tensor_cache[it["id"]] = eval_tf(rgb).unsqueeze(0).numpy().astype(np.float32)

    sample_x = tensor_cache[items[0]["id"]]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        base_sessions, hard_sessions = {}, {}
        base_sizes, hard_sizes, train_losses = [], [], []

        for f in range(n_folds):
            tr_items = [it for it in items if it["fold"] != f]
            calib_items = select_stratified_calib(tr_items, k=CALIB_SIZE, seed=100 + f)
            assert all(it["fold"] != f for it in calib_items), "Calibration leakage!"
            calib_arrays = [tensor_cache[it["id"]] for it in calib_items]

            bm = build_mobilenetv2(num_classes)
            bm.load_state_dict(torch.load(PROJ_DIR / "models" / f"student_kd_f{f}_s42.pt", map_location="cpu", weights_only=True))
            bm.eval()
            b_fp32 = tmp_dir / f"base_f{f}.onnx"
            b_prep = tmp_dir / f"base_f{f}_prep.onnx"
            b_int8 = tmp_dir / f"base_f{f}_int8.onnx"
            export_onnx(bm, b_fp32)
            quantize_model_static(b_fp32, b_prep, b_int8, calib_arrays)
            base_sizes.append(file_size_bytes(b_int8))
            bs = make_cpu_session(b_int8, num_threads=1)
            base_sessions[f] = (bs, bs.get_inputs()[0].name)

            ft0 = time.perf_counter()
            hm, loss = harden_one_fold(f, tr_items, images_cache, num_classes, device)
            train_losses.append(round(loss, 4))
            print(f"[INFO] Hardened fold {f} in {time.perf_counter()-ft0:.1f}s (final loss={loss:.4f})", flush=True)

            h_fp32 = tmp_dir / f"hard_f{f}.onnx"
            h_prep = tmp_dir / f"hard_f{f}_prep.onnx"
            h_int8 = tmp_dir / f"hard_f{f}_int8.onnx"
            export_onnx(hm, h_fp32)
            quantize_model_static(h_fp32, h_prep, h_int8, calib_arrays)
            hard_sizes.append(file_size_bytes(h_int8))
            hs = make_cpu_session(h_int8, num_threads=1)
            hard_sessions[f] = (hs, hs.get_inputs()[0].name)

            if f == 0:
                torch.save(hm.state_dict(), RESULTS_DIR / "student_kd_hardened_f0_s42.pt")
                shutil.copy2(h_int8, RESULTS_DIR / "student_kd_hardened_f0_s42_int8.onnx")

        before = eval_suite_onnx(base_sessions, items, images_cache, eval_tf, items_by_id, stats_by_id, classes, "Baseline INT8")
        after = eval_suite_onnx(hard_sessions, items, images_cache, eval_tf, items_by_id, stats_by_id, classes, "Hardened INT8")

        base_f0_bench = benchmark_onnx_cpu(PROJ_DIR / "models" / "final_student_mobilenetv2_int8.onnx", sample_x, num_threads=1)
        hard_f0_bench = benchmark_onnx_cpu(RESULTS_DIR / "student_kd_hardened_f0_s42_int8.onnx", sample_x, num_threads=1)

    out = {
        "recipe": {
            "base_ckpt": "project/models/student_kd_f{0..4}_s42.pt",
            "teacher": "project/models/teacher_resnet50_f{0..4}.pt (clean view, fold-locked)",
            "epochs": HARDEN_EPOCHS,
            "batch_size": BATCH_SIZE,
            "backbone_lr": BACKBONE_LR,
            "head_lr": HEAD_LR,
            "kd_temp": KD_TEMP,
            "kd_alpha": KD_ALPHA,
            "class_weight_pow": CLASS_WEIGHT_POW,
            "label_smoothing": LABEL_SMOOTHING,
            "corruptions": "35% clean, 35% Gauss noise sigma~U(0.03,0.22), 18% Gauss blur r~U(0.5,2.0), 12% JPEG q in [10,50]; ColorJitter(0.45,0.30,0.35,0.04)",
            "quantization": "static INT8 QDQ, per_channel=True, QUInt8 act, QInt8 weight, MinMax, 64 train-only stratified images/fold",
            "final_train_loss_by_fold": train_losses,
        },
        "before_int8_oof": before,
        "after_int8_oof": after,
        "deployment_budget": {
            "baseline_mean_size_mb": round(float(np.mean(base_sizes) / 1e6), 4),
            "hardened_mean_size_mb": round(float(np.mean(hard_sizes) / 1e6), 4),
            "baseline_f0_1t_p50_ms": round(base_f0_bench["median_ms"], 4),
            "baseline_f0_1t_p95_ms": round(base_f0_bench["p95_ms"], 4),
            "hardened_f0_1t_p50_ms": round(hard_f0_bench["median_ms"], 4),
            "hardened_f0_1t_p95_ms": round(hard_f0_bench["p95_ms"], 4),
            "size_pass_le_5mb": bool(np.mean(hard_sizes) / 1e6 <= 5.0),
            "latency_pass_le_50ms": bool(hard_f0_bench["median_ms"] <= 50.0),
        },
        "artifact_policy": "Staged in lab11/results/student_kd_hardened_f0_s42_int8.onnx to preserve reproducible Labs 01-10 and project/ artifacts.",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "project_harden_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    make_comparison_plot(before, after, RESULTS_DIR / "project_harden_comparison.png")
    print(f"\n[SUCCESS] Budget: size={out['deployment_budget']['hardened_mean_size_mb']:.2f} MB (pass={out['deployment_budget']['size_pass_le_5mb']}), "
          f"1t p50={out['deployment_budget']['hardened_f0_1t_p50_ms']:.2f} ms (base {out['deployment_budget']['baseline_f0_1t_p50_ms']:.2f} ms), "
          f"elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
