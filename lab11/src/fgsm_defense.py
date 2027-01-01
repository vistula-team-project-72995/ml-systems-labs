import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "lab07" / "src"))
from common import FlexCNN, MEAN, STD, set_seed

EPS_LIST = [0.0, 0.01, 0.02, 0.05, 0.1]
DIAG_EPS = 0.03
ADV_EPOCHS = 5
BATCH_SIZE = 128
ADV_LR = 0.01
SEED = 42


def load_fashion_x01(val_size=5000, seed=SEED):
    data_root = REPO_ROOT / "data"
    download = not (data_root / "FashionMNIST" / "raw").exists()
    tr = datasets.FashionMNIST(str(data_root), train=True, download=download)
    te = datasets.FashionMNIST(str(data_root), train=False, download=download)

    X = (tr.data.float() / 255.0).unsqueeze(1)
    y = tr.targets.clone()
    Xte = (te.data.float() / 255.0).unsqueeze(1)
    yte = te.targets.clone()

    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    va, tr_idx = perm[:val_size], perm[val_size:]
    return X[tr_idx], y[tr_idx], X[va], y[va], Xte, yte


def norm_fn(x01):
    return (x01 - MEAN) / STD


def fgsm_attack(model, x01, y, eps):
    if eps == 0.0:
        return x01.detach()
    was_training = model.training
    model.eval()
    x_adv = x01.detach().clone().requires_grad_(True)
    logits = model(norm_fn(x_adv))
    loss = F.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, x_adv)[0]
    x_adv = torch.clamp(x_adv.detach() + eps * grad.sign(), 0.0, 1.0)
    if was_training:
        model.train()
    return x_adv


def eval_fgsm_curve(model, X01, y, eps_values, bs=500):
    model.eval()
    res = {}
    for eps in eps_values:
        correct = 0
        for i in range(0, len(y), bs):
            xb = X01[i:i + bs]
            yb = y[i:i + bs]
            x_in = fgsm_attack(model, xb, yb, eps)
            with torch.inference_mode():
                preds = model(norm_fn(x_in)).argmax(dim=1)
            correct += int((preds == yb).sum().item())
        res[f"{eps:.2f}"] = round(correct / len(y), 4)
    return res


def adv_train_50_50(base_model, Xtr, ytr, Xva, yva, epochs=ADV_EPOCHS, bs=BATCH_SIZE, lr=ADV_LR, eps=DIAG_EPS, seed=SEED):
    set_seed(seed)
    model = copy.deepcopy(base_model)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0)
    gen = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen)
        loss_sum = 0.0
        steps = 0
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx]
            yb = ytr[idx]
            half = bs // 2
            x_clean = xb[:half]
            y_clean = yb[:half]
            x_adv = fgsm_attack(model, xb[half:], yb[half:], eps)
            y_adv = yb[half:]

            x_mix = torch.cat([x_clean, x_adv], dim=0)
            y_mix = torch.cat([y_clean, y_adv], dim=0)

            logits = model(norm_fn(x_mix))
            loss = F.cross_entropy(logits, y_mix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        val_clean = eval_fgsm_curve(model, Xva, yva, [0.0])["0.00"]
        val_adv = eval_fgsm_curve(model, Xva, yva, [eps])[f"{eps:.2f}"]
        dt = time.perf_counter() - t0
        history.append({
            "epoch": ep,
            "train_loss": round(loss_sum / steps, 4),
            "val_clean_acc": val_clean,
            "val_adv03_acc": val_adv,
            "epoch_time_s": round(dt, 2),
        })
        print(
            f"  [adv_train] ep {ep}/{epochs} loss={loss_sum/steps:.4f} "
            f"val_clean={val_clean*100:.2f}% val_adv(0.03)={val_adv*100:.2f}% ({dt:.1f}s)",
            flush=True,
        )
    return model, history


def make_plot(res, out_path):
    xs = res["epsilons"]
    b_ys = [res["baseline"]["curve"][f"{e:.2f}"] * 100.0 for e in xs]
    a_ys = [res["adv_trained"]["curve"][f"{e:.2f}"] * 100.0 for e in xs]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    ax.plot(xs, b_ys, marker="o", linewidth=2.2, color="#dc2626", label="Baseline FlexCNN")
    ax.plot(xs, a_ys, marker="s", linewidth=2.2, color="#16a34a", label="Adv-Trained (50/50, eps=0.03)")
    for x, yb, ya in zip(xs, b_ys, a_ys):
        ax.annotate(f"{yb:.1f}%", (x, yb), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color="#b91c1c")
        ax.annotate(f"{ya:.1f}%", (x, ya), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#15803d")
    ax.set_xlabel("FGSM epsilon (pixel space [0, 1])")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("FGSM Accuracy Curve (n=10,000)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax2 = axes[1]
    labels = ["Clean (0.00)", "eps=0.03 (train)", "eps=0.05", "eps=0.10"]
    b_bar = [
        res["baseline"]["curve"]["0.00"] * 100.0,
        res["baseline"]["diag_eps_0.03"] * 100.0,
        res["baseline"]["curve"]["0.05"] * 100.0,
        res["baseline"]["curve"]["0.10"] * 100.0,
    ]
    a_bar = [
        res["adv_trained"]["curve"]["0.00"] * 100.0,
        res["adv_trained"]["diag_eps_0.03"] * 100.0,
        res["adv_trained"]["curve"]["0.05"] * 100.0,
        res["adv_trained"]["curve"]["0.10"] * 100.0,
    ]
    idx = np.arange(len(labels))
    w = 0.36
    ax2.bar(idx - w / 2, b_bar, w, color="#dc2626", label="Baseline")
    ax2.bar(idx + w / 2, a_bar, w, color="#16a34a", label="Adv-Trained")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Clean vs. Robust Trade-Off")
    ax2.set_ylim(0, 102)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    set_seed(SEED)
    ckpt_path = REPO_ROOT / "lab07" / "results" / "checkpoints" / "baseline.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model = FlexCNN(**ck["spec"])
    base_model.load_state_dict(ck["state"])
    base_model.eval()

    Xtr, ytr, Xva, yva, Xte, yte = load_fashion_x01(val_size=5000, seed=SEED)
    all_eps = sorted(set(EPS_LIST + [DIAG_EPS]))

    print("[INFO] Evaluating baseline FlexCNN against FGSM...", flush=True)
    base_all = eval_fgsm_curve(base_model, Xte, yte, all_eps)
    print("  baseline:", base_all, flush=True)

    print(f"[INFO] Adversarial fine-tuning (50% clean + 50% FGSM eps={DIAG_EPS}, {ADV_EPOCHS} epochs, lr={ADV_LR})...", flush=True)
    adv_model, history = adv_train_50_50(base_model, Xtr, ytr, Xva, yva)
    torch.save({"spec": adv_model.spec, "state": adv_model.state_dict()}, RESULTS_DIR / "flexcnn_adv_eps003.pt")

    print("[INFO] Evaluating adversarially trained FlexCNN against FGSM...", flush=True)
    adv_all = eval_fgsm_curve(adv_model, Xte, yte, all_eps)
    print("  adv_trained:", adv_all, flush=True)

    out = {
        "base_model": str(ckpt_path.relative_to(REPO_ROOT)),
        "defense": f"Fine-tune from baseline.pt for {ADV_EPOCHS} epochs (SGD lr={ADV_LR}, mom=0.9, cosine), 50% clean + 50% FGSM eps={DIAG_EPS} per batch (bs={BATCH_SIZE})",
        "seed": SEED,
        "epsilons": EPS_LIST,
        "baseline": {
            "curve": {f"{e:.2f}": base_all[f"{e:.2f}"] for e in EPS_LIST},
            "diag_eps_0.03": base_all[f"{DIAG_EPS:.2f}"],
        },
        "adv_trained": {
            "curve": {f"{e:.2f}": adv_all[f"{e:.2f}"] for e in EPS_LIST},
            "diag_eps_0.03": adv_all[f"{DIAG_EPS:.2f}"],
        },
        "deltas_pp": {
            f"{e:.2f}": round((adv_all[f"{e:.2f}"] - base_all[f"{e:.2f}"]) * 100.0, 2) for e in all_eps
        },
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "fgsm_metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    make_plot(out, RESULTS_DIR / "fgsm_tradeoff.png")
    print(f"[SUCCESS] Saved fgsm_metrics.json, fgsm_tradeoff.png, and flexcnn_adv_eps003.pt ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
