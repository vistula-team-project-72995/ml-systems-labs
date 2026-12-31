import csv
import json
from collections import Counter
from pathlib import Path

F = chr(96) * 3


def write_data_card(proj: Path, ds: dict, classes: list) -> None:
    cls_rows = "\n".join(
        f"| {c} | {ds['raw_class_counts'][c]} | {ds['dedup_class_counts'][c]} | "
        f"{ds['raw_class_counts'][c] - ds['dedup_class_counts'][c]} | "
        f"{ds['dedup_class_counts'][c] / ds['n_dedup'] * 100:.1f}% |"
        for c in classes
    )
    dup_rows = "\n".join(
        f"| `{r['removed_path']}` | `{r['kept_path']}` | {r['hamming_dist']} | "
        f"{r['class_kept']} | {'yes' if r['split_removed'] != r['split_kept'] else 'no'} |"
        for r in ds["removed_duplicates"]
    )
    fold_header = "| Fold | " + " | ".join(classes) + " | Total |\n|---|" + "---|" * (len(classes) + 1)
    fold_rows = "\n".join(
        f"| `{fk}` | " + " | ".join(str(fc.get(c, 0)) for c in classes) + f" | {sum(fc.values())} |"
        for fk, fc in sorted(ds["fold_class_counts"].items())
    )
    text = f"""# Data Card — Azerbaijani Cuisine Dataset (Coursework Split)

**Student:** Umud Kalbizada (ID: 72995) | **Course:** Machine Learning (`CII5SE039CI`), Group 01

## 1. Source & Licensing
- **Primary dataset:** [`{ds['dataset']}`](https://huggingface.co/datasets/{ds['dataset']}) (A. R. Mammadli, ADA University `CSCI4701`), MIT license.
- **Pretraining data:** `ImageNet-1K` via `torchvision` (`ResNet50_Weights.IMAGENET1K_V2`, `MobileNet_V2_Weights.IMAGENET1K_V1`).
- **Copyright caveat:** Images were scraped from websites and some carry watermarks, so original photo copyrights are unverified. Raw images and thumbnails (`data/`, `results/sample_grid.png`) are **gitignored**.

## 2. Dataset Statistics & Deduplication
- **Raw files:** `{ds['n_raw']}` valid `640×640` RGB JPEGs (`18.9 MB`); original splits: `train={ds['orig_split_counts']['train']}`, `valid={ds['orig_split_counts']['valid']}`, `test={ds['orig_split_counts']['test']}`.
- **Deduplication:** Exact SHA-256 **or** 64-bit DCT perceptual hash (`d ≤ {ds['phash_threshold']}`), keeping highest-resolution image.
- **Result:** `{ds['n_raw']} → {ds['n_dedup']}` images (`{ds['n_removed']}` near-duplicates removed; `0` exact SHA-256; `0` cross-class collisions).
- **Cross-split leakage caught:** `4` of `{ds['n_removed']}` removed pairs crossed original splits (`2` `test`↔`train` Dolma, `1` `valid`↔`train` Pakhlava, `1` `valid`↔`train` Soups).

| Class | Raw | Deduplicated | Removed | Share |
|---|---:|---:|---:|---:|
{cls_rows}

### Removed Near-Duplicate Pairs (`pHash d ≤ {ds['phash_threshold']}`)
| Removed Path | Kept Path | Hamming `d` | Class | Crossed Split? |
|---|---|---:|---|---|
{dup_rows}

## 3. Evaluation Split (`splits/splits.json`)
Merged after deduplication and split with `StratifiedKFold(n_splits={ds['n_folds']}, shuffle=True, random_state={ds['seed']})` (`63–64` images/fold; 1 image ≈ `1.56–1.59 pp`).

{fold_header}
{fold_rows}

## 4. Preprocessing & Limitations
- Pretrained backbones use ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- Linear probe `StandardScaler` and INT8 calibration (`64` stratified images/fold) fit strictly inside each fold's training split.
- **Limitations:** Small sample size (`n={ds['n_dedup']}`, only `6` `pakhlava`/fold); class imbalance (`dolma` 36.2% vs `pakhlava` 9.4%, mitigated via `sqrt` inverse-frequency weights); domain shift vs. handheld phone photos; closed 5-class space (no rejection class). Optional Wikimedia Baku landmarks extension omitted to keep strictly 5 food classes.

## 5. Reproducibility
{F}bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('{ds['dataset']}', repo_type='dataset', local_dir='project/data/raw')"
python project/src/prepare_data.py
{F}
"""
    (proj / "data_card.md").write_text(text.strip() + "\n", encoding="utf-8")


def write_model_card(proj: Path, ds: dict, m: dict, per_class_table: str) -> None:
    classes = m["classes"]
    t = m["teacher_resnet50_fp32"]
    s_f32_kd = m["student_mobilenetv2_fp32_kd"]
    s_i8_nokd = m["student_mobilenetv2_int8_nokd"]
    s_i8_kd = m["student_mobilenetv2_int8_kd"]
    chk = m["budget_checks"]
    best_tag = chk["best_deployable_variant"].replace("student_mobilenetv2_int8_", "")
    best = s_i8_kd if best_tag == "kd" else s_i8_nokd
    comp_vs_t = t["size_mb"] / best["size_mb"]
    speedup_1t = t["latency_1t"]["median_ms"] / best["latency_1t"]["median_ms"]
    drop_kd = (s_i8_kd["acc_mean"] - s_f32_kd["acc_mean"]) * 100
    gap_over = abs(chk["teacher_acc_gap_pp"]) - 2.0
    text = f"""# Model Card — Azerbaijani Cuisine Mobile Classifier (`MobileNetV2` INT8)

**Artifact:** `project/models/final_student_mobilenetv2_int8.onnx` (fold 0, seed 42; metrics below are 5-fold × 3-seed CV)  
**Selected Variant:** `{chk['best_deployable_variant']}` | **Author:** Umud Kalbizada (72995) — `CII5SE039CI` Group 01

## 1. Overview & Intended Use
- **Task:** 5-class food classification (`{', '.join(classes)}`).
- **Architecture:** `MobileNetV2` (`{best['params']:,}` params, `10.55×` fewer than `ResNet-50`'s `{t['params']:,}`).
- **Pipeline:** Fine-tuned `ResNet-50` teacher → KD (`T={m['kd']['temp']}`, `α={m['kd']['alpha']}`) into `MobileNetV2` → static INT8 QDQ (`per_channel=True`, `QUInt8` activations, `QInt8` weights, `MinMax` on 64 train-only images/fold).
- **Intended / out-of-scope:** Offline coursework prototype on CPU/mobile-class hardware. Not for dietary/allergy safety, non-food/OOD scenes (no rejection class), or commercial release without licensed phone-camera data.

## 2. Metrics (5-Fold CV, ONNX Runtime CPU)
- **Accuracy (`n={best['n_runs']}`):** `{best['acc_mean']*100:.2f}% ± {best['acc_std']*100:.2f}%` | **Macro-F1:** `{best['f1_mean']*100:.2f}% ± {best['f1_std']*100:.2f}%`
- **Size:** `{best['size_mb']:.2f} MB` (`{best['size_mib']:.2f} MiB`) — **PASS** (`≤ 5 MB`, `{comp_vs_t:.1f}×` smaller than teacher)
- **Latency (`batch=1, 224×224`, 100 runs):** 1-thread p50 `{best['latency_1t']['median_ms']:.2f} ms` (`p95={best['latency_1t']['p95_ms']:.2f}`, `p99={best['latency_1t']['p99_ms']:.2f}`) — **PASS** (`≤ 50 ms`, `{speedup_1t:.1f}×` faster); default-threads p50 `{best['latency_default_threads']['median_ms']:.2f} ms`
- **Gap vs. teacher:** `{best['paired_delta_vs_teacher']['acc_delta_pp_mean']:+.2f} ± {best['paired_delta_vs_teacher']['acc_delta_pp_std']:.2f} pp` acc, `{best['paired_delta_vs_teacher']['f1_delta_pp_mean']:+.2f} ± {best['paired_delta_vs_teacher']['f1_delta_pp_std']:.2f} pp` macro-F1 — **MISS** (`{gap_over:.2f} pp` past `-2.00 pp` limit)
- **90% target:** **MISS** (`{best['acc_mean']*100:.2f}%` vs. `90.00%`; teacher: `{t['acc_mean']*100:.2f}%`)

### Per-Class Performance (OOF `n={ds['n_dedup']}`, seed 42, `{m['best_int8_oof_s42_n_errors']}` errors)
| Class | Support | Teacher Prec | Teacher Rec | Teacher F1 | Final INT8 Prec | Final INT8 Rec | Final INT8 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{per_class_table}

## 3. Caveats & Usage
- Leakage-controlled: pHash dedup before splitting, fold-locked teachers, final-epoch eval (no val peeking), train-only calibration.
- High variance from `n={ds['n_dedup']}` (`±3.80%`); static `MinMax` INT8 cost `{abs(drop_kd):.2f} pp` on the KD student.
- Latency measured on Apple Silicon ARM64 CPU via ONNX Runtime — real mid-range phones will differ.
- **Input:** float32 `input` `[1, 3, 224, 224]` (RGB resize 256, center-crop 224, `[0,1]`, ImageNet norm). **Output:** `logits` `[1, 5]` ordered `{classes}`.
"""
    (proj / "model_card.md").write_text(text.strip() + "\n", encoding="utf-8")


def build_report_tables(m: dict) -> tuple[str, str]:
    lp = m["baseline_linear_probe"]
    t = m["teacher_resnet50_fp32"]
    s_f32_nokd = m["student_mobilenetv2_fp32_nokd"]
    s_f32_kd = m["student_mobilenetv2_fp32_kd"]
    s_i8_nokd = m["student_mobilenetv2_int8_nokd"]
    s_i8_kd = m["student_mobilenetv2_int8_kd"]

    def row(name, fmt, d, sz, l1, ld, delta):
        return (
            f"| {name} | {fmt} | {d['n_runs']} | {d['acc_mean']*100:.2f} ± {d['acc_std']*100:.2f} | "
            f"{d['f1_mean']*100:.2f} ± {d['f1_std']*100:.2f} | {sz} | {l1} | {ld} | {delta:+.2f} |"
        )

    main_table = "\n".join([
        "| Model | Format | Runs | Acc (%) | Macro-F1 (%) | Size (MB) | 1t p50 (ms) | def-t p50 (ms) | Δ Acc (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        row("Linear probe (frozen MobileNetV2)", "sklearn", lp, "N/A", "N/A", "N/A", (lp["acc_mean"] - t["acc_mean"]) * 100),
        row("Teacher ResNet-50", "FP32 ONNX", t, f"{t['size_mb']:.2f}", f"{t['latency_1t']['median_ms']:.2f}", f"{t['latency_default_threads']['median_ms']:.2f}", 0.0),
        row("Student MobileNetV2 (no KD)", "FP32 ONNX", s_f32_nokd, f"{s_f32_nokd['size_mb']:.2f}", f"{s_f32_nokd['latency_1t']['median_ms']:.2f}", f"{s_f32_nokd['latency_default_threads']['median_ms']:.2f}", s_f32_nokd["paired_delta_vs_teacher"]["acc_delta_pp_mean"]),
        row("Student MobileNetV2 (+KD)", "FP32 ONNX", s_f32_kd, f"{s_f32_kd['size_mb']:.2f}", f"{s_f32_kd['latency_1t']['median_ms']:.2f}", f"{s_f32_kd['latency_default_threads']['median_ms']:.2f}", s_f32_kd["paired_delta_vs_teacher"]["acc_delta_pp_mean"]),
        row("Student MobileNetV2 (no KD)", "INT8 QDQ", s_i8_nokd, f"{s_i8_nokd['size_mb']:.2f}", f"{s_i8_nokd['latency_1t']['median_ms']:.2f}", f"{s_i8_nokd['latency_default_threads']['median_ms']:.2f}", s_i8_nokd["paired_delta_vs_teacher"]["acc_delta_pp_mean"]),
        row("**Student MobileNetV2 (+KD, final)**", "**INT8 QDQ**", s_i8_kd, f"**{s_i8_kd['size_mb']:.2f}**", f"**{s_i8_kd['latency_1t']['median_ms']:.2f}**", f"**{s_i8_kd['latency_default_threads']['median_ms']:.2f}**", s_i8_kd["paired_delta_vs_teacher"]["acc_delta_pp_mean"]),
    ])
    paired_rows = [
        f"| {lbl} | {d['paired_delta_vs_teacher']['acc_delta_pp_mean']:+.2f} ± {d['paired_delta_vs_teacher']['acc_delta_pp_std']:.2f} | "
        f"{d['paired_delta_vs_teacher']['f1_delta_pp_mean']:+.2f} ± {d['paired_delta_vs_teacher']['f1_delta_pp_std']:.2f} |"
        for lbl, d in [
            ("MobileNetV2 FP32 (no KD)", s_f32_nokd),
            ("MobileNetV2 FP32 (+KD)", s_f32_kd),
            ("MobileNetV2 INT8 (no KD)", s_i8_nokd),
            ("MobileNetV2 INT8 (+KD)", s_i8_kd),
        ]
    ]
    paired_table = "\n".join(["| Student variant | Δ Acc vs. Teacher (pp) | Δ Macro-F1 vs. Teacher (pp) |", "|---|---:|---:|"] + paired_rows)
    return main_table, paired_table


def write_report(proj: Path, ds: dict, tm: dict, m: dict, main_table: str, paired_table: str, per_class_table: str, conf_table: str) -> None:
    lp = m["baseline_linear_probe"]
    t = m["teacher_resnet50_fp32"]
    s_f32_nokd, s_f32_kd = m["student_mobilenetv2_fp32_nokd"], m["student_mobilenetv2_fp32_kd"]
    s_i8_nokd, s_i8_kd = m["student_mobilenetv2_int8_nokd"], m["student_mobilenetv2_int8_kd"]
    chk = m["budget_checks"]
    best_tag = chk["best_deployable_variant"].replace("student_mobilenetv2_int8_", "")
    best = s_i8_kd if best_tag == "kd" else s_i8_nokd
    comp_vs_t, comp_vs_s = t["size_mb"] / best["size_mb"], s_f32_kd["size_mb"] / best["size_mb"]
    speedup_1t = t["latency_1t"]["median_ms"] / best["latency_1t"]["median_ms"]
    f32_diff = (s_f32_kd["acc_mean"] - s_f32_nokd["acc_mean"]) * 100
    int8_diff = (s_i8_kd["acc_mean"] - s_i8_nokd["acc_mean"]) * 100
    drop_kd = (s_i8_kd["acc_mean"] - s_f32_kd["acc_mean"]) * 100
    drop_nokd = (s_i8_nokd["acc_mean"] - s_f32_nokd["acc_mean"]) * 100
    oof_t_acc = t["oof_classification_report"]["accuracy"]
    oof_b_acc = m["best_int8_oof_s42_classification_report"]["accuracy"]
    gap_over = abs(chk["teacher_acc_gap_pp"]) - 2.0
    text = f"""# Individual Project Report: Compact Azerbaijani Dish Classifier

**Student:** Umud Kalbizada (ID: 72995) | **Course:** Machine Learning (`CII5SE039CI`), Group 01  
**Dataset:** `ARMammadli/azerbaijani-cuisine` (`324` raw → `{ds['n_dedup']}` deduplicated images, 5 classes)  
**Training:** Apple Silicon `{tm['device']}` (`{tm['elapsed_sec']}s`) | **Benchmark:** ONNX Runtime CPU (`batch=1, 224×224`, 20 warm-up + 100 runs)

## 1. Summary & Budget Verification
| Requirement | Target | Measured (`{chk['best_deployable_variant']}`) | Status |
|---|---|---:|---|
| Model size | `≤ 5.00 MB` | `{chk['size_mb']:.2f} MB` (`{chk['size_mib']:.2f} MiB`) | **PASS** (`{comp_vs_t:.1f}×` vs. teacher) |
| CPU latency (p50) | `≤ 50.00 ms` | `{chk['latency_1t_median_ms']:.2f} ms` (1t) / `{chk['latency_default_median_ms']:.2f} ms` (def-t) | **PASS** (`{speedup_1t:.1f}×` vs. teacher) |
| Gap vs. teacher | `≥ -2.00 pp` | `{chk['teacher_acc_gap_pp']:+.2f} pp` | **MISS** (`{gap_over:.2f} pp` past cap) |
| Accuracy target | `≥ 90.00%` | `{best['acc_mean']*100:.2f}% ± {best['acc_std']*100:.2f}%` | **MISS** (teacher: `{t['acc_mean']*100:.2f}%`) |

FP32 students passed the `-2 pp` gap (`{s_f32_nokd['paired_delta_vs_teacher']['acc_delta_pp_mean']:+.2f}` no KD, `{s_f32_kd['paired_delta_vs_teacher']['acc_delta_pp_mean']:+.2f}` +KD); static `MinMax` INT8 pushed it just past `-2 pp`.

## 2. Dataset Audit & Setup
- pHash (`d ≤ {ds['phash_threshold']}`) removed `{ds['n_removed']}` near-duplicates (`4` crossed original splits), leaving `{ds['n_dedup']}` images in stratified 5-fold CV (`splits/splits.json`, seed `{ds['seed']}`). See [`data_card.md`](data_card.md) and [`model_card.md`](model_card.md).
- Dropped optional Wikimedia Baku landmarks; skipped extra dish photos since teacher (`{t['acc_mean']*100:.2f}%`) stayed below the 97% ceiling trigger; used ImageNet normalization for pretrained backbones.
- **Models:** Frozen `MobileNetV2` linear probe; `ResNet-50` teacher (`{t['params']:,}` params, 3+12 epochs); `MobileNetV2` students (`{best['params']:,}` params, 5 folds × 3 seeds, 3+17 epochs) with/without KD (`T={m['kd']['temp']}, α={m['kd']['alpha']}`); ONNX opset 17 (`parity={t['parity_max_abs_diff']:.2e}` teacher, `{s_f32_nokd['parity_max_abs_diff']:.2e}` student); static INT8 QDQ on `64` train-only images/fold.

![Class distribution raw vs deduplicated](results/class_distribution.png)

## 3. Results & Key Findings
{main_table}

{paired_table}

![5-fold CV ablation metrics](results/ablation_metrics.png)
![Accuracy vs serialized model size](results/budget_tradeoff.png)
![CPU latency comparison](results/latency_comparison.png)

1. **Transfer learning:** Fine-tuning gained `+{(t['acc_mean']-lp['acc_mean'])*100:.2f} pp` (`ResNet-50`) and `+{(s_f32_nokd['acc_mean']-lp['acc_mean'])*100:.2f} pp` (`MobileNetV2` no KD) over the `{lp['acc_mean']*100:.2f}%` linear probe.
2. **Distillation:** Fixed `T={m['kd']['temp']}, α={m['kd']['alpha']}` did not raise mean FP32 accuracy (`{f32_diff:+.2f} pp`) but reduced variance (`{s_f32_nokd['acc_std']*100:.2f}% → {s_f32_kd['acc_std']*100:.2f}%`). Under INT8, `+KD` and `no KD` tied (`{int8_diff:+.2f} pp`).
3. **Quantization:** Shrank `MobileNetV2` `{comp_vs_s:.2f}×` (`{s_f32_kd['size_mb']:.2f} → {s_i8_kd['size_mb']:.2f} MB`, `{comp_vs_t:.1f}×` vs. teacher) and sped up 1t CPU `{s_f32_kd['latency_1t']['median_ms']/s_i8_kd['latency_1t']['median_ms']:.2f}×` (`{s_f32_kd['latency_1t']['median_ms']:.2f} → {s_i8_kd['latency_1t']['median_ms']:.2f} ms`, `{speedup_1t:.1f}×` vs. teacher) for `{drop_kd:+.2f} pp` (+KD) / `{drop_nokd:+.2f} pp` (no KD).

## 4. Error Analysis (OOF `n={ds['n_dedup']}`, seed 42)
Teacher OOF: `{oof_t_acc*100:.2f}%` | Final INT8 (`{best_tag}`): `{oof_b_acc*100:.2f}%` (`{m['best_int8_oof_s42_n_errors']}` errors logged in `results/error_samples.csv`).

| Class | Support | Teacher Prec | Teacher Rec | Teacher F1 | Final INT8 Prec | Final INT8 Rec | Final INT8 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{per_class_table}

| True → Predicted | Count |
|---|---:|
{conf_table}

![Confusion matrices teacher vs final INT8 student](results/confusion_matrices.png)

- `pakhlava` held **100.0% precision** in both models despite only 30 images. `kebabs` dropped sharpest (`83.3% → 72.9%` recall).

## 5. Next Steps & Reproducibility
- Test `Entropy`/`Percentile` calibration or QAT to close the `{gap_over:.2f} pp` gap; sweep `(T, α)` inside inner training folds; add licensed phone photos (esp. `kebabs`/`plov`/`pakhlava`) + rejection class; benchmark on-device (CoreML / TFLite / ORT Mobile).
- Re-run: `prepare_data.py` → `train_models.py` → `export_quantize_bench.py` → `generate_docs.py` inside `project/src/`. Raw data, `.pt` checkpoints, teacher ONNX, and `results/sample_grid.png` are gitignored.
"""
    (proj / "report.md").write_text(text.strip() + "\n", encoding="utf-8")


def main():
    proj = Path("project")
    res = proj / "results"
    ds = json.loads((res / "data_summary.json").read_text(encoding="utf-8"))
    tm = json.loads((res / "train_metrics.json").read_text(encoding="utf-8"))
    m = json.loads((res / "metrics.json").read_text(encoding="utf-8"))
    with (res / "error_samples.csv").open("r", encoding="utf-8") as f:
        errors = list(csv.DictReader(f))

    classes = m["classes"]
    oof_t = m["teacher_resnet50_fp32"]["oof_classification_report"]
    oof_b = m["best_int8_oof_s42_classification_report"]
    per_class_table = "\n".join(
        f"| {c} | {int(oof_t[c]['support'])} | {oof_t[c]['precision']*100:.1f}% | {oof_t[c]['recall']*100:.1f}% | {oof_t[c]['f1-score']*100:.1f}% | "
        f"{oof_b[c]['precision']*100:.1f}% | {oof_b[c]['recall']*100:.1f}% | {oof_b[c]['f1-score']*100:.1f}% |"
        for c in classes
    )
    conf_pairs = Counter((r["true_class"], r["pred_class"]) for r in errors)
    conf_table = "\n".join(f"| {tr} → {pr} | {cnt} |" for (tr, pr), cnt in conf_pairs.most_common(8)) or "| (none) | 0 |"

    main_table, paired_table = build_report_tables(m)
    write_data_card(proj, ds, classes)
    write_model_card(proj, ds, m, per_class_table)
    write_report(proj, ds, tm, m, main_table, paired_table, per_class_table, conf_table)
    print("Wrote project/data_card.md, project/model_card.md, project/report.md")


if __name__ == "__main__":
    main()
