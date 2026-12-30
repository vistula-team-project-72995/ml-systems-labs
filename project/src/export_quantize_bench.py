import csv
import inspect
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEEDS = [42, 43, 44]
CALIB_SIZE = 64
WARMUP_RUNS = 20
BENCH_RUNS = 100


def make_eval_tf():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_resnet50(num_classes: int) -> nn.Module:
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, num_classes))
    return m


def build_mobilenetv2(num_classes: int) -> nn.Module:
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier[1].in_features, num_classes))
    return m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def file_size_bytes(onnx_path: Path) -> int:
    total = onnx_path.stat().st_size
    sidecar = Path(str(onnx_path) + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return total


def export_onnx(model: nn.Module, out_path: Path) -> None:
    model.eval().cpu()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **kwargs)


class ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, arrays: list[np.ndarray]):
        self.input_name = input_name
        self.arrays = arrays
        self._iter = iter([{self.input_name: a} for a in self.arrays])

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter([{self.input_name: a} for a in self.arrays])


def make_cpu_session(onnx_path: Path, num_threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads > 0:
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def eval_onnx(sess: ort.InferenceSession, val_items: list[dict], tensor_cache: dict[int, np.ndarray]):
    inp_name = sess.get_inputs()[0].name
    y_true, y_pred, ids, probs_all, logits_all = [], [], [], [], []
    for it in val_items:
        x = tensor_cache[it["id"]]
        logits = sess.run(None, {inp_name: x})[0][0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        y_true.append(it["label"])
        y_pred.append(int(np.argmax(probs)))
        ids.append(it["id"])
        probs_all.append(probs.tolist())
        logits_all.append(logits.tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "ids": ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_all,
        "logits": logits_all,
    }


def quantize_model_static(fp32_path: Path, prep_path: Path, int8_path: Path, calib_arrays: list[np.ndarray]) -> None:
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        src_path = prep_path
    except Exception:
        src_path = fp32_path

    tmp_sess = make_cpu_session(src_path, num_threads=1)
    inp_name = tmp_sess.get_inputs()[0].name
    del tmp_sess

    reader = ArrayCalibrationReader(inp_name, calib_arrays)
    quantize_static(
        model_input=str(src_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )


def benchmark_onnx_cpu(onnx_path: Path, sample_x: np.ndarray, num_threads: int = 1, warmup: int = WARMUP_RUNS, runs: int = BENCH_RUNS) -> dict:
    sess = make_cpu_session(onnx_path, num_threads=num_threads)
    inp_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {inp_name: sample_x})
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        sess.run(None, {inp_name: sample_x})
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "threads": num_threads if num_threads > 0 else "default",
        "warmup": warmup,
        "runs": runs,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def summarize_runs(rows: list[dict]) -> dict:
    accs = [r["accuracy"] for r in rows]
    f1s = [r["macro_f1"] for r in rows]
    return {
        "n_runs": len(rows),
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs, ddof=1)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)),
        "runs": rows,
    }


def paired_delta_vs_teacher(student_runs: list[dict], teacher_runs: list[dict], n_folds: int) -> dict:
    t_by_fold = {r["fold"]: r for r in teacher_runs}
    d_acc, d_f1 = [], []
    for f in range(n_folds):
        s_acc = np.mean([r["accuracy"] for r in student_runs if r["fold"] == f])
        s_f1 = np.mean([r["macro_f1"] for r in student_runs if r["fold"] == f])
        d_acc.append(s_acc - t_by_fold[f]["accuracy"])
        d_f1.append(s_f1 - t_by_fold[f]["macro_f1"])
    return {
        "acc_delta_pp_mean": float(np.mean(d_acc) * 100),
        "acc_delta_pp_std": float(np.std(d_acc, ddof=1) * 100),
        "f1_delta_pp_mean": float(np.mean(d_f1) * 100),
        "f1_delta_pp_std": float(np.std(d_f1, ddof=1) * 100),
    }


def select_stratified_calib(tr_items: list[dict], k: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_cls = {}
    for it in tr_items:
        by_cls.setdefault(it["label"], []).append(it)
    for lst in by_cls.values():
        rng.shuffle(lst)
    total = len(tr_items)
    picked = []
    for cls, lst in sorted(by_cls.items()):
        quota = max(1, round(k * len(lst) / total))
        picked.extend(lst[:quota])
    rng.shuffle(picked)
    if len(picked) > k:
        picked = picked[:k]
    elif len(picked) < k:
        used_ids = {it["id"] for it in picked}
        rest = [it for it in tr_items if it["id"] not in used_ids]
        rng.shuffle(rest)
        picked.extend(rest[: k - len(picked)])
    return picked


def main():
    raw_dir = Path("project/data/raw")
    splits_path = Path("project/splits/splits.json")
    models_dir = Path("project/models")
    results_dir = Path("project/results")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_metrics = json.loads((results_dir / "train_metrics.json").read_text(encoding="utf-8"))
    oof_prev = json.loads((results_dir / "oof_predictions.json").read_text(encoding="utf-8"))

    classes = splits["classes"]
    num_classes = len(classes)
    n_folds = splits["n_folds"]
    items = splits["items"]

    # Precompute eval tensors (1, 3, 224, 224) float32 once
    eval_tf = make_eval_tf()
    tensor_cache = {}
    for it in items:
        with Image.open(raw_dir / it["rel_path"]) as im:
            t = eval_tf(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            tensor_cache[it["id"]] = t

    sample_x = tensor_cache[items[0]["id"]]

    # Parameter counts
    teacher_params = count_params(build_resnet50(num_classes))
    student_params = count_params(build_mobilenetv2(num_classes))
    print(f"Params: ResNet-50={teacher_params:,} | MobileNetV2(5-class)={student_params:,} ({teacher_params/student_params:.2f}x smaller)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Export & benchmark Teacher ResNet-50 FP32 (fold 0)
        print("\n=== Teacher ResNet-50 ONNX FP32 (fold 0 parity & benchmark) ===")
        t_model = build_resnet50(num_classes)
        t_model.load_state_dict(torch.load(models_dir / "teacher_resnet50_f0.pt", map_location="cpu", weights_only=True))
        t_model.eval()
        t_onnx = models_dir / "teacher_resnet50_f0.onnx"
        export_onnx(t_model, t_onnx)
        t_bytes = file_size_bytes(t_onnx)
        t_sess = make_cpu_session(t_onnx, num_threads=1)
        f0_val = [it for it in items if it["fold"] == 0]
        with torch.no_grad():
            pt_logits = t_model(torch.from_numpy(tensor_cache[f0_val[0]["id"]])).numpy()
        ort_logits = t_sess.run(None, {t_sess.get_inputs()[0].name: tensor_cache[f0_val[0]["id"]]})[0]
        t_parity = float(np.max(np.abs(pt_logits - ort_logits)))
        t_bench_1t = benchmark_onnx_cpu(t_onnx, sample_x, num_threads=1)
        t_bench_def = benchmark_onnx_cpu(t_onnx, sample_x, num_threads=0)
        print(
            f"  size={t_bytes/1e6:.2f} MB ({t_bytes/(1024**2):.2f} MiB) | parity={t_parity:.2e} | "
            f"CPU 1t p50={t_bench_1t['median_ms']:.2f} ms (p95={t_bench_1t['p95_ms']:.2f}) | "
            f"default-t p50={t_bench_def['median_ms']:.2f} ms"
        )

        # 2. Export & static-INT8-quantize all 15 runs of both student variants
        variant_results = {}
        variant_oof_s42 = {}
        saved_paths = {}

        for tag, ckpt_prefix in [("nokd", "student_nokd"), ("kd", "student_kd")]:
            print(f"\n=== Student MobileNetV2 ({tag}): ONNX FP32 + Static INT8 (5 folds x {len(SEEDS)} seeds) ===")
            fp32_runs, int8_runs = [], []
            fp32_sizes, int8_sizes = [], []
            oof_int8_s42 = {"ids": [], "y_true": [], "y_pred": [], "probs": []}
            parity_max = 0.0

            for f in range(n_folds):
                tr_items = [it for it in items if it["fold"] != f]
                va_items = [it for it in items if it["fold"] == f]
                # Strict train-only stratified calibration set per fold
                calib_items = select_stratified_calib(tr_items, k=CALIB_SIZE, seed=100 + f)
                assert all(it["fold"] != f for it in calib_items), "Calibration leakage!"
                calib_arrays = [tensor_cache[it["id"]] for it in calib_items]

                for s in SEEDS:
                    ckpt = models_dir / f"{ckpt_prefix}_f{f}_s{s}.pt"
                    s_model = build_mobilenetv2(num_classes)
                    s_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                    s_model.eval()

                    fp32_path = tmp_dir / f"{tag}_f{f}_s{s}_fp32.onnx"
                    prep_path = tmp_dir / f"{tag}_f{f}_s{s}_prep.onnx"
                    int8_path = tmp_dir / f"{tag}_f{f}_s{s}_int8.onnx"

                    export_onnx(s_model, fp32_path)
                    quantize_model_static(fp32_path, prep_path, int8_path, calib_arrays)

                    fp32_sizes.append(file_size_bytes(fp32_path))
                    int8_sizes.append(file_size_bytes(int8_path))

                    sess_f32 = make_cpu_session(fp32_path, num_threads=1)
                    sess_i8 = make_cpu_session(int8_path, num_threads=1)

                    if f == 0 and s == SEEDS[0]:
                        with torch.no_grad():
                            pt_out = s_model(torch.from_numpy(tensor_cache[va_items[0]["id"]])).numpy()
                        ort_out = sess_f32.run(None, {sess_f32.get_inputs()[0].name: tensor_cache[va_items[0]["id"]]})[0]
                        parity_max = max(parity_max, float(np.max(np.abs(pt_out - ort_out))))
                        # Keep fold-0 seed-42 deployable artifacts
                        dst_f32 = models_dir / f"student_mobilenetv2_{tag}_fp32_f0_s42.onnx"
                        dst_i8 = models_dir / f"student_mobilenetv2_{tag}_int8_f0_s42.onnx"
                        shutil.copy2(fp32_path, dst_f32)
                        shutil.copy2(int8_path, dst_i8)
                        saved_paths[tag] = {"fp32": dst_f32, "int8": dst_i8}

                    m_f32 = eval_onnx(sess_f32, va_items, tensor_cache)
                    m_i8 = eval_onnx(sess_i8, va_items, tensor_cache)

                    fp32_runs.append({"fold": f, "seed": s, "accuracy": m_f32["accuracy"], "macro_f1": m_f32["macro_f1"]})
                    int8_runs.append({"fold": f, "seed": s, "accuracy": m_i8["accuracy"], "macro_f1": m_i8["macro_f1"]})

                    if s == SEEDS[0]:
                        oof_int8_s42["ids"].extend(m_i8["ids"])
                        oof_int8_s42["y_true"].extend(m_i8["y_true"])
                        oof_int8_s42["y_pred"].extend(m_i8["y_pred"])
                        oof_int8_s42["probs"].extend(m_i8["probs"])

                    print(
                        f"  f{f} s{s}: FP32 acc={m_f32['accuracy']:.4f} f1={m_f32['macro_f1']:.4f} | "
                        f"INT8 acc={m_i8['accuracy']:.4f} f1={m_i8['macro_f1']:.4f} "
                        f"({(m_i8['accuracy']-m_f32['accuracy'])*100:+.2f} pp)"
                    )

            # Benchmark saved fold-0 seed-42 FP32 & INT8 artifacts
            b_f32_1t = benchmark_onnx_cpu(saved_paths[tag]["fp32"], sample_x, num_threads=1)
            b_f32_def = benchmark_onnx_cpu(saved_paths[tag]["fp32"], sample_x, num_threads=0)
            b_i8_1t = benchmark_onnx_cpu(saved_paths[tag]["int8"], sample_x, num_threads=1)
            b_i8_def = benchmark_onnx_cpu(saved_paths[tag]["int8"], sample_x, num_threads=0)

            s_f32 = summarize_runs(fp32_runs)
            s_i8 = summarize_runs(int8_runs)
            s_f32.update({
                "size_mb": float(np.mean(fp32_sizes) / 1e6),
                "size_mib": float(np.mean(fp32_sizes) / (1024**2)),
                "params": student_params,
                "parity_max_abs_diff": parity_max,
                "latency_1t": b_f32_1t,
                "latency_default_threads": b_f32_def,
                "paired_delta_vs_teacher": paired_delta_vs_teacher(fp32_runs, train_metrics["models"]["teacher_resnet50_fp32"]["runs"], n_folds),
            })
            s_i8.update({
                "size_mb": float(np.mean(int8_sizes) / 1e6),
                "size_mib": float(np.mean(int8_sizes) / (1024**2)),
                "compression_vs_student_fp32": float(np.mean(fp32_sizes) / np.mean(int8_sizes)),
                "compression_vs_teacher_fp32": float(t_bytes / np.mean(int8_sizes)),
                "params": student_params,
                "latency_1t": b_i8_1t,
                "latency_default_threads": b_i8_def,
                "paired_delta_vs_teacher": paired_delta_vs_teacher(int8_runs, train_metrics["models"]["teacher_resnet50_fp32"]["runs"], n_folds),
            })
            variant_results[tag] = {"fp32": s_f32, "int8": s_i8}
            variant_oof_s42[tag] = oof_int8_s42

    # Choose best deployable INT8 variant by mean 5-fold x 3-seed accuracy (tie-break macro-F1)
    best_tag = max(
        ["nokd", "kd"],
        key=lambda t: (variant_results[t]["int8"]["acc_mean"], variant_results[t]["int8"]["f1_mean"]),
    )
    final_model_path = models_dir / "final_student_mobilenetv2_int8.onnx"
    shutil.copy2(saved_paths[best_tag]["int8"], final_model_path)

    # Save updated OOF predictions & error audit CSV
    oof_all = dict(oof_prev)
    oof_all["student_mobilenetv2_int8_nokd_s42"] = variant_oof_s42["nokd"]
    oof_all["student_mobilenetv2_int8_kd_s42"] = variant_oof_s42["kd"]
    (results_dir / "oof_predictions.json").write_text(json.dumps(oof_all), encoding="utf-8")

    teacher_oof = oof_all["teacher_resnet50_fp32"]
    best_oof = variant_oof_s42[best_tag]
    id_to_item = {it["id"]: it for it in items}

    err_rows = []
    for img_id, yt, yp, probs in zip(best_oof["ids"], best_oof["y_true"], best_oof["y_pred"], best_oof["probs"]):
        if yt != yp:
            it = id_to_item[img_id]
            err_rows.append({
                "id": img_id,
                "rel_path": it["rel_path"],
                "fold": it["fold"],
                "true_class": classes[yt],
                "pred_class": classes[yp],
                "pred_conf": round(float(probs[yp]), 4),
                "true_conf": round(float(probs[yt]), 4),
            })
    err_rows.sort(key=lambda r: (r["true_class"], r["fold"], r["id"]))
    with (results_dir / "error_samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "rel_path", "fold", "true_class", "pred_class", "pred_conf", "true_conf"])
        w.writeheader()
        w.writerows(err_rows)

    t_cls_report = classification_report(teacher_oof["y_true"], teacher_oof["y_pred"], target_names=classes, output_dict=True)
    b_cls_report = classification_report(best_oof["y_true"], best_oof["y_pred"], target_names=classes, output_dict=True)

    teacher_summary = dict(train_metrics["models"]["teacher_resnet50_fp32"])
    teacher_summary.update({
        "size_mb": float(t_bytes / 1e6),
        "size_mib": float(t_bytes / (1024**2)),
        "params": teacher_params,
        "parity_max_abs_diff": t_parity,
        "latency_1t": t_bench_1t,
        "latency_default_threads": t_bench_def,
        "oof_classification_report": t_cls_report,
    })

    best_int8_res = variant_results[best_tag]["int8"]
    acc_gap_pp = (best_int8_res["acc_mean"] - teacher_summary["acc_mean"]) * 100
    f1_gap_pp = (best_int8_res["f1_mean"] - teacher_summary["f1_mean"]) * 100

    checks = {
        "best_deployable_variant": f"student_mobilenetv2_int8_{best_tag}",
        "final_model_path": str(final_model_path),
        "size_mb": round(best_int8_res["size_mb"], 4),
        "size_mib": round(best_int8_res["size_mib"], 4),
        "size_budget_pass_le_5mb": bool(best_int8_res["size_mb"] <= 5.0 and best_int8_res["size_mib"] <= 5.0),
        "latency_1t_median_ms": round(best_int8_res["latency_1t"]["median_ms"], 4),
        "latency_default_median_ms": round(best_int8_res["latency_default_threads"]["median_ms"], 4),
        "latency_budget_pass_le_50ms": bool(best_int8_res["latency_1t"]["median_ms"] <= 50.0),
        "teacher_acc_gap_pp": round(acc_gap_pp, 2),
        "teacher_f1_gap_pp": round(f1_gap_pp, 2),
        "gap_budget_pass_le_2pp": bool(acc_gap_pp >= -2.0),
        "target_90_acc_pass": bool(best_int8_res["acc_mean"] >= 0.90),
    }

    metrics = {
        "dataset": splits["dataset"],
        "classes": classes,
        "n_raw": splits["n_raw"],
        "n_dedup": splits["n_dedup"],
        "n_folds": n_folds,
        "seeds": SEEDS,
        "calibration": {"method": "MinMax", "format": "QDQ", "per_channel": True, "activation": "QUInt8", "weight": "QInt8", "samples_per_fold": CALIB_SIZE, "train_only": True},
        "kd": {"temp": train_metrics["kd_temp"], "alpha": train_metrics["kd_alpha"]},
        "baseline_linear_probe": train_metrics["models"]["linear_probe"],
        "teacher_resnet50_fp32": teacher_summary,
        "student_mobilenetv2_fp32_nokd": variant_results["nokd"]["fp32"],
        "student_mobilenetv2_fp32_kd": variant_results["kd"]["fp32"],
        "student_mobilenetv2_int8_nokd": variant_results["nokd"]["int8"],
        "student_mobilenetv2_int8_kd": variant_results["kd"]["int8"],
        "best_int8_oof_s42_classification_report": b_cls_report,
        "best_int8_oof_s42_n_errors": len(err_rows),
        "budget_checks": checks,
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Also write compact CSV summary table
    csv_rows = [
        ("Linear probe (MobileNetV2 frozen)", train_metrics["models"]["linear_probe"], None, None),
        ("Teacher ResNet-50 (FP32 ONNX)", teacher_summary, teacher_summary["size_mb"], teacher_summary["latency_1t"]["median_ms"]),
        ("Student MobileNetV2 (FP32, no KD)", variant_results["nokd"]["fp32"], variant_results["nokd"]["fp32"]["size_mb"], variant_results["nokd"]["fp32"]["latency_1t"]["median_ms"]),
        ("Student MobileNetV2 (FP32, +KD)", variant_results["kd"]["fp32"], variant_results["kd"]["fp32"]["size_mb"], variant_results["kd"]["fp32"]["latency_1t"]["median_ms"]),
        ("Student MobileNetV2 (INT8, no KD)", variant_results["nokd"]["int8"], variant_results["nokd"]["int8"]["size_mb"], variant_results["nokd"]["int8"]["latency_1t"]["median_ms"]),
        ("Student MobileNetV2 (INT8, +KD)", variant_results["kd"]["int8"], variant_results["kd"]["int8"]["size_mb"], variant_results["kd"]["int8"]["latency_1t"]["median_ms"]),
    ]
    with (results_dir / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_runs", "acc_mean_pct", "acc_std_pct", "f1_mean_pct", "f1_std_pct", "size_mb", "cpu_1t_p50_ms"])
        for label, d, sz, lat in csv_rows:
            w.writerow([
                label, d["n_runs"],
                f"{d['acc_mean']*100:.2f}", f"{d['acc_std']*100:.2f}",
                f"{d['f1_mean']*100:.2f}", f"{d['f1_std']*100:.2f}",
                f"{sz:.2f}" if sz is not None else "N/A",
                f"{lat:.2f}" if lat is not None else "N/A",
            ])

    # --- Plot 1: Ablation bar chart (Acc & Macro-F1 with ±1 std) ---
    labels_short = ["Linear\nProbe", "ResNet-50\nTeacher\n(FP32)", "MobileNetV2\nno KD\n(FP32)", "MobileNetV2\n+KD\n(FP32)", "MobileNetV2\nno KD\n(INT8)", "MobileNetV2\n+KD\n(INT8)"]
    dicts = [
        train_metrics["models"]["linear_probe"],
        teacher_summary,
        variant_results["nokd"]["fp32"],
        variant_results["kd"]["fp32"],
        variant_results["nokd"]["int8"],
        variant_results["kd"]["int8"],
    ]
    x = np.arange(len(labels_short))
    wb = 0.36
    acc_m = [d["acc_mean"] * 100 for d in dicts]
    acc_s = [d["acc_std"] * 100 for d in dicts]
    f1_m = [d["f1_mean"] * 100 for d in dicts]
    f1_s = [d["f1_std"] * 100 for d in dicts]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - wb / 2, acc_m, wb, yerr=acc_s, capsize=3, label="Accuracy (%)", color="#2f5d8a")
    ax.bar(x + wb / 2, f1_m, wb, yerr=f1_s, capsize=3, label="Macro-F1 (%)", color="#7aa0c4")
    ax.axhline(90.0, color="#2a8a4b", linestyle="--", linewidth=1.2, label="90% target")
    ax.axhline(teacher_summary["acc_mean"] * 100 - 2.0, color="#c0392b", linestyle=":", linewidth=1.4,
               label=f"Teacher - 2 pp ({teacher_summary['acc_mean']*100 - 2.0:.2f}%)")
    for i in range(len(x)):
        ax.text(x[i] - wb / 2, acc_m[i] + acc_s[i] + 0.5, f"{acc_m[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + wb / 2, f1_m[i] + f1_s[i] + 0.5, f"{f1_m[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=8.5)
    ax.set_ylim(75, 100)
    ax.set_ylabel("Score (%) — mean ± std")
    ax.set_title("5-Fold CV Ablation: Transfer Learning, Distillation & Static INT8 Quantization")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "ablation_metrics.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Confusion matrices (Teacher FP32 vs Best INT8 OOF seed 42) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, title, oof_d in [
        (axes[0], f"Teacher ResNet-50 FP32\n(OOF n={len(teacher_oof['y_true'])}, acc={accuracy_score(teacher_oof['y_true'], teacher_oof['y_pred'])*100:.2f}%)", teacher_oof),
        (axes[1], f"Final Student MobileNetV2 INT8 ({best_tag})\n(OOF seed=42 n={len(best_oof['y_true'])}, acc={accuracy_score(best_oof['y_true'], best_oof['y_pred'])*100:.2f}%)", best_oof),
    ]:
        cm = confusion_matrix(oof_d["y_true"], oof_d["y_pred"], labels=list(range(num_classes)))
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=9)
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=10)
        for i in range(num_classes):
            for j in range(num_classes):
                txt_color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=txt_color, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Budget tradeoff (Size MB vs Accuracy %) ---
    pts = [
        ("ResNet-50\n(FP32)", teacher_summary["size_mb"], teacher_summary["acc_mean"] * 100, teacher_summary["latency_1t"]["median_ms"], "#8e44ad"),
        ("MobileNetV2\nno KD (FP32)", variant_results["nokd"]["fp32"]["size_mb"], variant_results["nokd"]["fp32"]["acc_mean"] * 100, variant_results["nokd"]["fp32"]["latency_1t"]["median_ms"], "#2980b9"),
        ("MobileNetV2\n+KD (FP32)", variant_results["kd"]["fp32"]["size_mb"], variant_results["kd"]["fp32"]["acc_mean"] * 100, variant_results["kd"]["fp32"]["latency_1t"]["median_ms"], "#16a085"),
        ("MobileNetV2\nno KD (INT8)", variant_results["nokd"]["int8"]["size_mb"], variant_results["nokd"]["int8"]["acc_mean"] * 100, variant_results["nokd"]["int8"]["latency_1t"]["median_ms"], "#d35400"),
        ("MobileNetV2\n+KD (INT8)", variant_results["kd"]["int8"]["size_mb"], variant_results["kd"]["int8"]["acc_mean"] * 100, variant_results["kd"]["int8"]["latency_1t"]["median_ms"], "#c0392b"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axvline(5.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Size budget (5 MB)")
    ax.axhline(teacher_summary["acc_mean"] * 100 - 2.0, color="#2a8a4b", linestyle=":", linewidth=1.3, label="Teacher - 2 pp")
    ax.axvspan(0, 5.0, color="#e8f5e9", alpha=0.45, label="Fits ≤ 5 MB budget")
    for lbl, sz, ac, lat, col in pts:
        ax.scatter(sz, ac, s=110, color=col, zorder=5)
        dx = 1.8 if sz > 5 else 0.7
        dy = -0.35 if "KD (" in lbl else 0.22
        ax.annotate(f"{lbl}\n({sz:.2f} MB, {lat:.1f} ms)", (sz, ac), xytext=(sz + dx, ac + dy),
                    fontsize=7.5, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1.5, 220)
    ax.set_ylim(85.5, 92.0)
    ax.set_xlabel("Serialized ONNX Model Size (MB, log scale)")
    ax.set_ylabel("5-Fold CV Accuracy (%)")
    ax.set_title("Accuracy vs. Model Size (annotated with 1-thread CPU median latency)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "budget_tradeoff.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: CPU latency (median, p95, p99 — 1 thread) ---
    lat_labels = ["ResNet-50\nFP32", "MobileNetV2\nno KD FP32", "MobileNetV2\n+KD FP32", "MobileNetV2\nno KD INT8", "MobileNetV2\n+KD INT8"]
    lat_dicts = [
        teacher_summary["latency_1t"],
        variant_results["nokd"]["fp32"]["latency_1t"],
        variant_results["kd"]["fp32"]["latency_1t"],
        variant_results["nokd"]["int8"]["latency_1t"],
        variant_results["kd"]["int8"]["latency_1t"],
    ]
    x = np.arange(len(lat_labels))
    w3 = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    b1 = ax.bar(x - w3, [d["median_ms"] for d in lat_dicts], w3, label="Median (p50)", color="#2f5d8a")
    b2 = ax.bar(x, [d["p95_ms"] for d in lat_dicts], w3, label="p95", color="#6fa3cf")
    b3 = ax.bar(x + w3, [d["p99_ms"] for d in lat_dicts], w3, label="p99", color="#b8d0e6")
    ax.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.3, label="50 ms latency budget")
    for bars in (b1,):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lat_labels, fontsize=8.5)
    ax.set_ylabel("Single-image CPU Latency (ms, 1 thread)")
    ax.set_title("ONNX Runtime CPU Latency (batch=1, 224×224, 100 runs after 20 warm-up)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "latency_comparison.png", dpi=150)
    plt.close(fig)

    # Print final summary
    print("\n=== FINAL TABLE (5-fold CV, ONNX Runtime CPU) ===")
    for label, d, sz, lat in csv_rows:
        sz_s = f"{sz:6.2f} MB" if sz is not None else "      N/A"
        lt_s = f"{lat:6.2f} ms" if lat is not None else "      N/A"
        print(f"  {label:36s} | n={d['n_runs']:2d} | acc={d['acc_mean']*100:5.2f}±{d['acc_std']*100:4.2f}% | f1={d['f1_mean']*100:5.2f}±{d['f1_std']*100:4.2f}% | {sz_s} | {lt_s}")

    print("\n=== PAIRED FOLD DELTAS (vs ResNet-50 Teacher) ===")
    for key in ["student_mobilenetv2_fp32_nokd", "student_mobilenetv2_fp32_kd", "student_mobilenetv2_int8_nokd", "student_mobilenetv2_int8_kd"]:
        pd = metrics[key]["paired_delta_vs_teacher"]
        print(f"  {key:32s}: d_acc={pd['acc_delta_pp_mean']:+.2f}±{pd['acc_delta_pp_std']:.2f} pp | d_f1={pd['f1_delta_pp_mean']:+.2f}±{pd['f1_delta_pp_std']:.2f} pp")

    print("\n=== PER-CLASS RECALL / F1 (OOF n=318, seed=42) ===")
    print("  Teacher ResNet-50 FP32:")
    for c in classes:
        r = t_cls_report[c]
        print(f"    {c:10s}: prec={r['precision']*100:5.1f}% rec={r['recall']*100:5.1f}% f1={r['f1-score']*100:5.1f}% (n={int(r['support'])})")
    print(f"  Best Student INT8 ({best_tag}):")
    for c in classes:
        r = b_cls_report[c]
        print(f"    {c:10s}: prec={r['precision']*100:5.1f}% rec={r['recall']*100:5.1f}% f1={r['f1-score']*100:5.1f}% (n={int(r['support'])})")

    print("\n=== BUDGET CHECKS ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print(f"Misclassified samples logged: {len(err_rows)} -> project/results/error_samples.csv")
    print("Saved metrics.json, summary_table.csv, ablation_metrics.png, confusion_matrices.png, budget_tradeoff.png, latency_comparison.png")


if __name__ == "__main__":
    main()
