import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedKFold

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash_bits(img_rgb: Image.Image) -> np.ndarray:
    gray = img_rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    dct = dctn(arr, type=2, norm="ortho")[:8, :8].ravel()
    med = np.median(dct[1:])  # exclude DC term so brightness doesn't skew threshold
    return (dct > med).astype(np.uint8)


def bits_to_hex(bits: np.ndarray) -> str:
    return np.packbits(bits).tobytes().hex()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="project/data/raw")
    parser.add_argument("--out-splits", default="project/splits/splits.json")
    parser.add_argument("--out-pairs", default="project/splits/dedup_pairs.csv")
    parser.add_argument("--out-dir", default="project/results")
    parser.add_argument("--phash-thresh", type=int, default=6)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_splits).parent.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and ".cache" not in p.parts and p.suffix.lower() in IMG_EXTS
    )
    print(f"Found {len(image_paths)} image files under {raw_dir}")

    records = []
    phash_bits = []
    bad_files = []
    sizes = Counter()
    modes = Counter()

    for p in image_paths:
        rel = p.relative_to(raw_dir).as_posix()
        class_name = p.parent.name.lower()
        orig_split = p.parent.parent.name.lower()
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                modes[im.mode] += 1
                rgb = im.convert("RGB")
                w, h = rgb.size
                sizes[(w, h)] += 1
                bits = compute_phash_bits(rgb)
        except Exception as e:
            bad_files.append((rel, str(e)))
            continue

        records.append({
            "rel_path": rel,
            "class_name": class_name,
            "orig_split": orig_split,
            "width": w,
            "height": h,
            "sha256": sha256_file(p),
            "phash_hex": bits_to_hex(bits),
        })
        phash_bits.append(bits)

    if bad_files:
        print(f"CORRUPT/UNREADABLE ({len(bad_files)}):", bad_files)

    bits_mat = np.stack(phash_bits, axis=0)
    dist_mat = (bits_mat[:, None, :] != bits_mat[None, :, :]).sum(axis=-1)

    n = len(records)
    pairs_le10 = []
    exact_pairs = 0
    cross_split_le_thresh = 0
    cross_class_le_thresh = 0

    hist_counts = Counter()
    for i in range(n):
        for j in range(i + 1, n):
            d = int(dist_mat[i, j])
            sha_match = records[i]["sha256"] == records[j]["sha256"]
            if sha_match:
                exact_pairs += 1
            if d <= 12:
                hist_counts[d] += 1
            if sha_match or d <= 10:
                cross_split = records[i]["orig_split"] != records[j]["orig_split"]
                cross_class = records[i]["class_name"] != records[j]["class_name"]
                if (sha_match or d <= args.phash_thresh) and cross_split:
                    cross_split_le_thresh += 1
                if (sha_match or d <= args.phash_thresh) and cross_class:
                    cross_class_le_thresh += 1
                pairs_le10.append({
                    "i_path": records[i]["rel_path"],
                    "j_path": records[j]["rel_path"],
                    "hamming_dist": d,
                    "sha256_match": sha_match,
                    "i_class": records[i]["class_name"],
                    "j_class": records[j]["class_name"],
                    "i_split": records[i]["orig_split"],
                    "j_split": records[j]["orig_split"],
                    "cross_split": cross_split,
                    "cross_class": cross_class,
                })

    pairs_le10.sort(key=lambda r: (not r["sha256_match"], r["hamming_dist"], r["i_path"]))
    with Path(args.out_pairs).open("w", newline="", encoding="utf-8") as f:
        fields = [
            "i_path", "j_path", "hamming_dist", "sha256_match",
            "i_class", "j_class", "i_split", "j_split", "cross_split", "cross_class"
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pairs_le10)

    # Raw summaries
    orig_split_counts = Counter(r["orig_split"] for r in records)
    raw_class_counts = Counter(r["class_name"] for r in records)
    print(f"Valid images: {n} | modes: {dict(modes)}")
    print(f"Top image sizes: {sizes.most_common(5)}")
    print(f"Original splits: {dict(sorted(orig_split_counts.items()))}")
    print(f"Raw classes: {dict(sorted(raw_class_counts.items()))}")
    print(f"Exact SHA-256 duplicate pairs: {exact_pairs}")
    print("pHash Hamming distance histogram (d<=12):", {k: hist_counts[k] for k in sorted(hist_counts)})
    print(
        f"Pairs with d<={args.phash_thresh} (or exact): "
        f"{sum(1 for p in pairs_le10 if p['sha256_match'] or p['hamming_dist'] <= args.phash_thresh)} "
        f"(cross-split={cross_split_le_thresh}, cross-class={cross_class_le_thresh})"
    )
    if pairs_le10:
        print("Closest pairs (up to 20):")
        for row in pairs_le10[:20]:
            flag = ""
            if row["cross_class"]:
                flag += " [CROSS-CLASS!]"
            if row["cross_split"]:
                flag += " [cross-split]"
            print(
                f"  d={row['hamming_dist']:2d} sha={int(row['sha256_match'])} "
                f"{row['i_path']} <-> {row['j_path']}{flag}"
            )

    # Deduplicate via Union-Find (exact SHA-256 OR pHash d <= thresh)
    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if records[i]["sha256"] == records[j]["sha256"] or int(dist_mat[i, j]) <= args.phash_thresh:
                uf.union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    kept_idx = []
    removed = []
    cross_class_clusters = 0
    for idxs in clusters.values():
        # Prefer largest pixel area, then deterministic path order
        idxs_sorted = sorted(idxs, key=lambda idx: (-(records[idx]["width"] * records[idx]["height"]), records[idx]["rel_path"]))
        keep = idxs_sorted[0]
        kept_idx.append(keep)
        cls_set = {records[k]["class_name"] for k in idxs_sorted}
        if len(cls_set) > 1:
            cross_class_clusters += 1
        for drop in idxs_sorted[1:]:
            removed.append({
                "removed_path": records[drop]["rel_path"],
                "kept_path": records[keep]["rel_path"],
                "hamming_dist": int(dist_mat[drop, keep]),
                "sha256_match": records[drop]["sha256"] == records[keep]["sha256"],
                "class_removed": records[drop]["class_name"],
                "class_kept": records[keep]["class_name"],
                "split_removed": records[drop]["orig_split"],
                "split_kept": records[keep]["orig_split"],
            })

    kept_idx.sort(key=lambda idx: records[idx]["rel_path"])
    classes = sorted({records[i]["class_name"] for i in kept_idx})
    cls2id = {c: i for i, c in enumerate(classes)}

    labels = np.array([cls2id[records[i]["class_name"]] for i in kept_idx], dtype=np.int64)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = np.zeros(len(kept_idx), dtype=np.int64)
    for fold_idx, (_, val_pos) in enumerate(skf.split(np.zeros(len(kept_idx)), labels)):
        folds[val_pos] = fold_idx

    items = []
    for pos, idx in enumerate(kept_idx):
        r = records[idx]
        items.append({
            "id": pos,
            "rel_path": r["rel_path"],
            "class_name": r["class_name"],
            "label": int(labels[pos]),
            "orig_split": r["orig_split"],
            "width": r["width"],
            "height": r["height"],
            "sha256": r["sha256"],
            "phash_hex": r["phash_hex"],
            "fold": int(folds[pos]),
        })

    dedup_class_counts = Counter(it["class_name"] for it in items)
    fold_dist = {}
    for f_idx in range(args.n_folds):
        fold_dist[f"fold_{f_idx}"] = dict(sorted(Counter(it["class_name"] for it in items if it["fold"] == f_idx).items()))

    splits_payload = {
        "dataset": "ARMammadli/azerbaijani-cuisine",
        "classes": classes,
        "phash_threshold": args.phash_thresh,
        "n_folds": args.n_folds,
        "seed": args.seed,
        "n_raw": n,
        "n_dedup": len(items),
        "n_removed": len(removed),
        "cross_class_clusters": cross_class_clusters,
        "bad_files": bad_files,
        "orig_split_counts": dict(sorted(orig_split_counts.items())),
        "raw_class_counts": dict(sorted(raw_class_counts.items())),
        "dedup_class_counts": dict(sorted(dedup_class_counts.items())),
        "fold_class_counts": fold_dist,
        "removed_duplicates": removed,
        "items": items,
    }
    Path(args.out_splits).write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")

    # Summary JSON for cards/report
    summary = {k: v for k, v in splits_payload.items() if k != "items"}
    (out_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nDeduplicated: {n} -> {len(items)} images (removed {len(removed)}, cross-class clusters={cross_class_clusters})")
    print("Dedup classes:", dict(sorted(dedup_class_counts.items())))
    for k, v in fold_dist.items():
        print(f"  {k}: {sum(v.values())} total -> {v}")

    # Plot 1: Class distribution (raw vs dedup)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(classes))
    w_bar = 0.36
    raw_vals = [raw_class_counts[c] for c in classes]
    ded_vals = [dedup_class_counts[c] for c in classes]
    b1 = ax.bar(x - w_bar / 2, raw_vals, w_bar, label=f"Raw (n={n})", color="#6b8eb5")
    b2 = ax.bar(x + w_bar / 2, ded_vals, w_bar, label=f"Deduplicated (n={len(items)})", color="#2f5d8a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_ylabel("Images")
    ax.set_title("Azerbaijani Cuisine Dataset — Raw vs. Deduplicated Class Counts")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Sample grid (3 images per class)
    fig, axes = plt.subplots(len(classes), 3, figsize=(6.5, 2.0 * len(classes)))
    if len(classes) == 1:
        axes = axes[None, :]
    for row_idx, cls in enumerate(classes):
        cls_items = [it for it in items if it["class_name"] == cls][:3]
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(cls_items):
                img = ImageOps.exif_transpose(Image.open(raw_dir / cls_items[col_idx]["rel_path"])).convert("RGB")
                ax.imshow(img.resize((224, 224), Image.Resampling.BILINEAR))
                if col_idx == 0:
                    ax.set_title(f"{cls} (n={dedup_class_counts[cls]})", loc="left", fontsize=10, fontweight="bold")
    fig.suptitle("Sample Images per Class (after deduplication)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "sample_grid.png", dpi=130)
    plt.close(fig)

    print(f"\nSaved: {args.out_splits}, {args.out_pairs}, {out_dir}/data_summary.json, class_distribution.png, sample_grid.png")


if __name__ == "__main__":
    main()
