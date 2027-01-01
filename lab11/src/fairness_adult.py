import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "lab04" / "src"))
from vector_ops import VectorizedTransformer

SEED = 72995
NUM_COLS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
ALL_CAT_COLS = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
SENSITIVE_COLS = ["sex", "race"]
MODEL_CAT_COLS = [c for c in ALL_CAT_COLS if c not in SENSITIVE_COLS]
MODEL_NUM_COLS = NUM_COLS + ["capital_net", "hours_per_age"]


def compute_group_metrics(y_true, y_pred, group_series, attr_name):
    rows = []
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    groups = pd.Series(group_series).astype(str).to_numpy()

    for g in sorted(np.unique(groups)):
        mask = groups == g
        yt = y_true[mask]
        yp = y_pred[mask]
        n = int(mask.sum())
        pos = int((yt == 1).sum())
        neg = int((yt == 0).sum())
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())

        acc = float((yt == yp).mean()) if n > 0 else float("nan")
        pr = float(yp.mean()) if n > 0 else float("nan")
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")

        rows.append({
            "attribute": attr_name,
            "group": g,
            "count": n,
            "pos_support": pos,
            "neg_support": neg,
            "accuracy": round(acc, 4),
            "positive_rate": round(pr, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        })

    prs = [r["positive_rate"] for r in rows if not np.isnan(r["positive_rate"])]
    tprs = [r["tpr"] for r in rows if not np.isnan(r["tpr"])]
    fprs = [r["fpr"] for r in rows if not np.isnan(r["fpr"])]

    dp_diff = float(max(prs) - min(prs)) if prs else 0.0
    tpr_diff = float(max(tprs) - min(tprs)) if tprs else 0.0
    fpr_diff = float(max(fprs) - min(fprs)) if fprs else 0.0
    eo_diff = max(tpr_diff, fpr_diff)

    summary = {
        "dp_diff": round(dp_diff, 4),
        "tpr_diff": round(tpr_diff, 4),
        "fpr_diff": round(fpr_diff, 4),
        "eo_diff": round(eo_diff, 4),
    }
    return rows, summary


def kamiran_calders_weights(groups_df, y_train, cols=("sex", "race")):
    g_key = groups_df[list(cols)].astype(str).agg("|".join, axis=1).to_numpy()
    y_arr = np.asarray(y_train, dtype=int)
    n = len(y_arr)
    weights = np.ones(n, dtype=np.float64)

    for g in np.unique(g_key):
        mask_g = g_key == g
        p_g = mask_g.sum() / n
        for label in (0, 1):
            mask_y = y_arr == label
            mask_gy = mask_g & mask_y
            n_gy = mask_gy.sum()
            if n_gy == 0:
                continue
            p_y = mask_y.sum() / n
            p_gy = n_gy / n
            weights[mask_gy] = (p_g * p_y) / p_gy

    weights = weights / weights.mean()
    return weights


def eval_overall(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
    }


def make_plot(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    for ax, attr in zip(axes[:2], SENSITIVE_COLS):
        base_rows = results["baseline"]["groups"][attr]
        mit_rows = results["reweighted"]["groups"][attr]
        labels = [r["group"] for r in base_rows]
        x = np.arange(len(labels))
        w = 0.36
        b_pr = [r["positive_rate"] for r in base_rows]
        m_pr = [r["positive_rate"] for r in mit_rows]
        ax.bar(x - w / 2, b_pr, w, label="Baseline", color="#2563eb")
        ax.bar(x + w / 2, m_pr, w, label="Reweighted", color="#16a34a")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Positive Prediction Rate")
        ax.set_title(
            f"{attr.capitalize()} Selection Rate\n"
            f"DP: {results['baseline']['fairness'][attr]['dp_diff']:.3f} -> "
            f"{results['reweighted']['fairness'][attr]['dp_diff']:.3f}"
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    ax3 = axes[2]
    cats = ["Accuracy", "F1 (>50K)", "Sex DP", "Sex EO", "Race DP", "Race EO"]
    b_vals = [
        results["baseline"]["overall"]["accuracy"],
        results["baseline"]["overall"]["f1"],
        results["baseline"]["fairness"]["sex"]["dp_diff"],
        results["baseline"]["fairness"]["sex"]["eo_diff"],
        results["baseline"]["fairness"]["race"]["dp_diff"],
        results["baseline"]["fairness"]["race"]["eo_diff"],
    ]
    m_vals = [
        results["reweighted"]["overall"]["accuracy"],
        results["reweighted"]["overall"]["f1"],
        results["reweighted"]["fairness"]["sex"]["dp_diff"],
        results["reweighted"]["fairness"]["sex"]["eo_diff"],
        results["reweighted"]["fairness"]["race"]["dp_diff"],
        results["reweighted"]["fairness"]["race"]["eo_diff"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax3.bar(x - w / 2, b_vals, w, label="Baseline", color="#2563eb")
    ax3.bar(x + w / 2, m_vals, w, label="Reweighted", color="#16a34a")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, rotation=25, ha="right", fontsize=8)
    ax3.set_ylabel("Metric Value")
    ax3.set_title("Utility vs. Fairness Gaps")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("[INFO] Loading UCI Adult (OpenML v2) via Lab 4 pipeline...", flush=True)
    raw = fetch_openml(name="adult", version=2, as_frame=True, parser="auto").frame.copy()
    if "class" in raw.columns:
        raw = raw.rename(columns={"class": "income"})

    y = (raw["income"].astype(str).str.strip().isin([">50K", ">50K."])).astype(int)
    X = raw.drop(columns=["income"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )

    train_combo = pd.concat([X_train, y_train], axis=1).drop_duplicates()
    y_train = train_combo["income"].astype(int).reset_index(drop=True)
    X_train = train_combo.drop(columns=["income"]).reset_index(drop=True)
    y_test = y_test.astype(int).reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    engine = VectorizedTransformer(NUM_COLS, ALL_CAT_COLS)
    engine.fit_from_train(X_train)

    X_tr_clean = X_train.pipe(engine.pipe_clean).pipe(engine.pipe_features)
    X_te_clean = X_test.pipe(engine.pipe_clean).pipe(engine.pipe_features)

    sens_train = X_tr_clean[SENSITIVE_COLS].copy()
    sens_test = X_te_clean[SENSITIVE_COLS].copy()

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()
    X_tr_mat = np.hstack([
        scaler.fit_transform(X_tr_clean[MODEL_NUM_COLS]),
        ohe.fit_transform(X_tr_clean[MODEL_CAT_COLS]),
    ])
    X_te_mat = np.hstack([
        scaler.transform(X_te_clean[MODEL_NUM_COLS]),
        ohe.transform(X_te_clean[MODEL_CAT_COLS]),
    ])

    clf_base = LogisticRegression(max_iter=1000, random_state=SEED)
    clf_base.fit(X_tr_mat, y_train)
    pred_base = clf_base.predict(X_te_mat)

    w_train = kamiran_calders_weights(sens_train, y_train, cols=("sex", "race"))
    clf_rw = LogisticRegression(max_iter=1000, random_state=SEED)
    clf_rw.fit(X_tr_mat, y_train, sample_weight=w_train)
    pred_rw = clf_rw.predict(X_te_mat)

    results = {
        "seed": SEED,
        "train_rows_dedup": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "model_features_excluded": SENSITIVE_COLS,
        "mitigation": "Kamiran-Calders intersectional reweighting on (sex, race) computed from train split only",
        "weight_range": [round(float(w_train.min()), 4), round(float(w_train.max()), 4)],
        "baseline": {"overall": eval_overall(y_test, pred_base), "groups": {}, "fairness": {}},
        "reweighted": {"overall": eval_overall(y_test, pred_rw), "groups": {}, "fairness": {}},
    }

    csv_rows = []
    for attr in SENSITIVE_COLS:
        b_rows, b_sum = compute_group_metrics(y_test, pred_base, sens_test[attr], attr)
        m_rows, m_sum = compute_group_metrics(y_test, pred_rw, sens_test[attr], attr)
        results["baseline"]["groups"][attr] = b_rows
        results["baseline"]["fairness"][attr] = b_sum
        results["reweighted"]["groups"][attr] = m_rows
        results["reweighted"]["fairness"][attr] = m_sum
        for r in b_rows:
            csv_rows.append({"model": "baseline", **r})
        for r in m_rows:
            csv_rows.append({"model": "reweighted", **r})

    (RESULTS_DIR / "fairness_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "fairness_table.csv", index=False)
    make_plot(results, RESULTS_DIR / "fairness_comparison.png")

    print("\n=== Task 3 Overall ===")
    print("Baseline  :", results["baseline"]["overall"])
    print("Reweighted:", results["reweighted"]["overall"])
    print("Weight range:", results["weight_range"])
    for attr in SENSITIVE_COLS:
        print(f"\n=== Fairness ({attr}) ===")
        print("Baseline  :", results["baseline"]["fairness"][attr])
        print("Reweighted:", results["reweighted"]["fairness"][attr])
        print(pd.DataFrame(results["baseline"]["groups"][attr]).to_string(index=False))
        print("-- reweighted --")
        print(pd.DataFrame(results["reweighted"]["groups"][attr]).to_string(index=False))


if __name__ == "__main__":
    main()
