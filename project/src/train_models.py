import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEEDS = [42, 43, 44]
TEACHER_SEED = 42
BATCH_SIZE = 32
KD_TEMP = 4.0
KD_ALPHA = 0.5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class InMemoryDataset(Dataset):
    def __init__(self, items, images_cache, tf):
        self.items = items
        self.images_cache = images_cache
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        x = self.tf(self.images_cache[it["id"]])
        return x, it["label"], it["id"]


def build_resnet50(num_classes: int) -> nn.Module:
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_f = m.fc.in_features
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, num_classes))
    return m


def build_mobilenetv2(num_classes: int) -> nn.Module:
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, num_classes))
    return m


def compute_sqrt_class_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = (len(labels) / (num_classes * np.maximum(counts, 1.0))) ** 0.5
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, y_pred, ids, probs_all, logits_all = [], [], [], [], []
    for x, y, img_ids in loader:
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        ids.extend(img_ids.numpy().tolist())
        probs_all.extend(probs.cpu().numpy().tolist())
        logits_all.extend(logits.cpu().numpy().tolist())
    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, average="macro"))
    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "ids": ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_all,
        "logits": logits_all,
    }


def train_linear_probe(items, images_cache, eval_tf, num_classes: int, n_folds: int, device: torch.device):
    print("\n=== Baseline: Frozen MobileNetV2 Linear Probe (5-fold CV) ===")
    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    backbone.classifier = nn.Identity()
    backbone.eval().to(device)

    all_ds = InMemoryDataset(items, images_cache, eval_tf)
    all_loader = DataLoader(all_ds, batch_size=64, shuffle=False, num_workers=0)
    feats_list, y_list, f_list, id_list = [], [], [], []
    id_to_fold = {it["id"]: it["fold"] for it in items}
    with torch.no_grad():
        for x, y, img_ids in all_loader:
            feat = backbone(x.to(device)).cpu().numpy()
            feats_list.append(feat)
            y_list.extend(y.numpy().tolist())
            id_list.extend(img_ids.numpy().tolist())
            f_list.extend([id_to_fold[int(i)] for i in img_ids.numpy().tolist()])

    X = np.concatenate(feats_list, axis=0)
    y = np.array(y_list)
    folds = np.array(f_list)
    ids_arr = np.array(id_list)

    fold_res = []
    oof_true, oof_pred, oof_ids = [], [], []
    for f in range(n_folds):
        tr = folds != f
        va = folds == f
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(X_tr, y[tr])
        pred = clf.predict(X_va)
        acc = float(accuracy_score(y[va], pred))
        mf1 = float(f1_score(y[va], pred, average="macro"))
        fold_res.append({"fold": f, "seed": 42, "accuracy": acc, "macro_f1": mf1})
        oof_true.extend(y[va].tolist())
        oof_pred.extend(pred.tolist())
        oof_ids.extend(ids_arr[va].tolist())
        print(f"  fold {f}: acc={acc:.4f} macro_f1={mf1:.4f}")

    accs = [r["accuracy"] for r in fold_res]
    f1s = [r["macro_f1"] for r in fold_res]
    print(f"  MEAN±STD: acc={np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f} | macro_f1={np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f}")
    return fold_res, {"ids": oof_ids, "y_true": oof_true, "y_pred": oof_pred}


def train_one_model(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_labels: list[int],
    num_classes: int,
    device: torch.device,
    seed: int,
    head_epochs: int,
    ft_epochs: int,
    head_lr: float,
    backbone_lr: float,
    teacher: nn.Module | None = None,
    kd_temp: float = KD_TEMP,
    kd_alpha: float = KD_ALPHA,
):
    seed_everything(seed)
    if arch == "resnet50":
        model = build_resnet50(num_classes).to(device)
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
    elif arch == "mobilenet_v2":
        model = build_mobilenetv2(num_classes).to(device)
        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
    else:
        raise ValueError(arch)

    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    class_weights = compute_sqrt_class_weights(train_labels, num_classes, device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    if teacher is not None:
        teacher.eval()

    def run_epoch(optimizer):
        model.train()
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            ce = ce_loss_fn(logits, y)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(x)
                log_p_s = F.log_softmax(logits / kd_temp, dim=1)
                p_t = F.softmax(t_logits / kd_temp, dim=1)
                kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * ce + kd_alpha * kd
            else:
                loss = ce
            loss.backward()
            optimizer.step()

    # Phase 1: train head only
    for p in backbone_params:
        p.requires_grad = False
    opt_head = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=1e-2)
    for _ in range(head_epochs):
        run_epoch(opt_head)

    # Phase 2: unfreeze full network with differential LR + cosine decay
    for p in backbone_params:
        p.requires_grad = True
    opt_ft = torch.optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr * 0.5},
    ], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_epochs, eta_min=1e-6)
    for _ in range(ft_epochs):
        run_epoch(opt_ft)
        sched.step()

    metrics = eval_model(model, val_loader, device)
    return model, metrics


def main():
    t0 = time.time()
    device = get_device()
    print(f"Using device: {device}")

    splits_path = Path("project/splits/splits.json")
    raw_dir = Path("project/data/raw")
    models_dir = Path("project/models")
    results_dir = Path("project/results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    classes = splits["classes"]
    num_classes = len(classes)
    n_folds = splits["n_folds"]
    items = splits["items"]

    # Preload all images in RAM once (318 x 640x640 RGB ~ 390 MB)
    print(f"Preloading {len(items)} images into memory...")
    images_cache = {}
    for it in items:
        with Image.open(raw_dir / it["rel_path"]) as im:
            images_cache[it["id"]] = ImageOps.exif_transpose(im).convert("RGB").copy()

    train_tf, eval_tf = make_transforms()

    # 1. Frozen MobileNetV2 linear probe baseline
    lp_folds, lp_oof = train_linear_probe(items, images_cache, eval_tf, num_classes, n_folds, device)

    # 2. Teacher: ResNet-50 (5 folds x 1 seed)
    print(f"\n=== Teacher: ResNet-50 FP32 fine-tuned (5 folds, seed={TEACHER_SEED}) ===")
    teacher_folds = []
    teacher_oof = {"ids": [], "y_true": [], "y_pred": [], "probs": []}
    for f in range(n_folds):
        tr_items = [it for it in items if it["fold"] != f]
        va_items = [it for it in items if it["fold"] == f]
        tr_loader = DataLoader(InMemoryDataset(tr_items, images_cache, train_tf),
                               batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        va_loader = DataLoader(InMemoryDataset(va_items, images_cache, eval_tf),
                               batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        tr_labels = [it["label"] for it in tr_items]

        ft0 = time.time()
        model, m = train_one_model(
            arch="resnet50",
            train_loader=tr_loader,
            val_loader=va_loader,
            train_labels=tr_labels,
            num_classes=num_classes,
            device=device,
            seed=TEACHER_SEED + f,
            head_epochs=3,
            ft_epochs=12,
            head_lr=2e-3,
            backbone_lr=1e-4,
            teacher=None,
        )
        torch.save(model.state_dict(), models_dir / f"teacher_resnet50_f{f}.pt")
        teacher_folds.append({"fold": f, "seed": TEACHER_SEED + f, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
        teacher_oof["ids"].extend(m["ids"])
        teacher_oof["y_true"].extend(m["y_true"])
        teacher_oof["y_pred"].extend(m["y_pred"])
        teacher_oof["probs"].extend(m["probs"])
        print(f"  fold {f}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} ({time.time() - ft0:.1f}s)")

    t_accs = [r["accuracy"] for r in teacher_folds]
    t_f1s = [r["macro_f1"] for r in teacher_folds]
    print(f"  MEAN±STD: acc={np.mean(t_accs):.4f}±{np.std(t_accs, ddof=1):.4f} | macro_f1={np.mean(t_f1s):.4f}±{np.std(t_f1s, ddof=1):.4f}")

    # 3. Student: MobileNetV2 FP32 (no KD) — 5 folds x 3 seeds
    print(f"\n=== Student: MobileNetV2 FP32 (no KD, 5 folds x {len(SEEDS)} seeds) ===")
    nokd_folds = []
    nokd_oof_s42 = {"ids": [], "y_true": [], "y_pred": [], "probs": []}
    for f in range(n_folds):
        tr_items = [it for it in items if it["fold"] != f]
        va_items = [it for it in items if it["fold"] == f]
        tr_loader = DataLoader(InMemoryDataset(tr_items, images_cache, train_tf),
                               batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        va_loader = DataLoader(InMemoryDataset(va_items, images_cache, eval_tf),
                               batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        tr_labels = [it["label"] for it in tr_items]
        for s in SEEDS:
            ft0 = time.time()
            model, m = train_one_model(
                arch="mobilenet_v2",
                train_loader=tr_loader,
                val_loader=va_loader,
                train_labels=tr_labels,
                num_classes=num_classes,
                device=device,
                seed=s + f * 10,
                head_epochs=3,
                ft_epochs=17,
                head_lr=3e-3,
                backbone_lr=3e-4,
                teacher=None,
            )
            torch.save(model.state_dict(), models_dir / f"student_nokd_f{f}_s{s}.pt")
            nokd_folds.append({"fold": f, "seed": s, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            if s == SEEDS[0]:
                nokd_oof_s42["ids"].extend(m["ids"])
                nokd_oof_s42["y_true"].extend(m["y_true"])
                nokd_oof_s42["y_pred"].extend(m["y_pred"])
                nokd_oof_s42["probs"].extend(m["probs"])
            print(f"  fold {f} seed {s}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} ({time.time() - ft0:.1f}s)")

    # 4. Student + KD: MobileNetV2 FP32 (+KD from fold-k teacher on-the-fly) — 5 folds x 3 seeds
    print(f"\n=== Student: MobileNetV2 FP32 (+KD T={KD_TEMP}, alpha={KD_ALPHA}, 5 folds x {len(SEEDS)} seeds) ===")
    kd_folds = []
    kd_oof_s42 = {"ids": [], "y_true": [], "y_pred": [], "probs": []}
    for f in range(n_folds):
        tr_items = [it for it in items if it["fold"] != f]
        va_items = [it for it in items if it["fold"] == f]
        tr_loader = DataLoader(InMemoryDataset(tr_items, images_cache, train_tf),
                               batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        va_loader = DataLoader(InMemoryDataset(va_items, images_cache, eval_tf),
                               batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        tr_labels = [it["label"] for it in tr_items]

        teacher = build_resnet50(num_classes).to(device)
        teacher.load_state_dict(torch.load(models_dir / f"teacher_resnet50_f{f}.pt", map_location=device, weights_only=True))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        for s in SEEDS:
            ft0 = time.time()
            model, m = train_one_model(
                arch="mobilenet_v2",
                train_loader=tr_loader,
                val_loader=va_loader,
                train_labels=tr_labels,
                num_classes=num_classes,
                device=device,
                seed=s + f * 10,
                head_epochs=3,
                ft_epochs=17,
                head_lr=3e-3,
                backbone_lr=3e-4,
                teacher=teacher,
                kd_temp=KD_TEMP,
                kd_alpha=KD_ALPHA,
            )
            torch.save(model.state_dict(), models_dir / f"student_kd_f{f}_s{s}.pt")
            kd_folds.append({"fold": f, "seed": s, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            if s == SEEDS[0]:
                kd_oof_s42["ids"].extend(m["ids"])
                kd_oof_s42["y_true"].extend(m["y_true"])
                kd_oof_s42["y_pred"].extend(m["y_pred"])
                kd_oof_s42["probs"].extend(m["probs"])
            print(f"  fold {f} seed {s}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} ({time.time() - ft0:.1f}s)")

    def summarize(rows):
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

    summary = {
        "device": str(device),
        "classes": classes,
        "seeds": SEEDS,
        "kd_temp": KD_TEMP,
        "kd_alpha": KD_ALPHA,
        "elapsed_sec": round(time.time() - t0, 1),
        "models": {
            "linear_probe": summarize(lp_folds),
            "teacher_resnet50_fp32": summarize(teacher_folds),
            "student_mobilenetv2_fp32_nokd": summarize(nokd_folds),
            "student_mobilenetv2_fp32_kd": summarize(kd_folds),
        },
    }
    (results_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (results_dir / "oof_predictions.json").write_text(json.dumps({
        "classes": classes,
        "linear_probe": lp_oof,
        "teacher_resnet50_fp32": teacher_oof,
        "student_mobilenetv2_fp32_nokd_s42": nokd_oof_s42,
        "student_mobilenetv2_fp32_kd_s42": kd_oof_s42,
    }), encoding="utf-8")

    print("\n=== SUMMARY (FP32 PyTorch, 5-fold CV) ===")
    for name, s in summary["models"].items():
        print(f"  {name:32s} (n={s['n_runs']:2d}): acc={s['acc_mean']*100:.2f}% ± {s['acc_std']*100:.2f}% | macro_f1={s['f1_mean']*100:.2f}% ± {s['f1_std']*100:.2f}%")
    print(f"Total time: {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
