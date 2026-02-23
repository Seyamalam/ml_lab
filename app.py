# -*- coding: utf-8 -*-
"""Preprocessing + EDA pipeline for PCOS ultrasound classification.

This script intentionally stops before model training.
It covers:
- data loading
- train/val/test split
- preprocessing transforms
- class imbalance sampling
- DataLoader construction
- EDA and preprocessing visualizations
"""

import os
import random
import csv
import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split
from torchvision import datasets, transforms
from torchvision import models

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
except Exception:  # pragma: no cover - optional dependency handling
    PCA = None
    TSNE = None


@dataclass
class Config:
    seed: int = 42
    data_dir: str = "/kaggle/input/pcos-xai-ultrasound-dataset/PCOS"
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    split_train: float = 0.8
    split_val: float = 0.1
    split_test: float = 0.1
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    max_images_for_size_eda: int = 500
    max_images_for_stats: int = 300
    max_images_for_quality_eda: int = 1000
    max_images_for_intensity_hist: int = 1200
    max_images_for_ext_stats: int = 5000
    max_images_for_dup_hash: int = 12000
    max_duplicate_examples: int = 20
    near_dup_hamming_threshold: int = 5
    near_dup_prefix_bits: int = 16
    quality_bad_samples_top_k: int = 25
    max_images_for_feature_viz: int = 1200
    feature_batch_size: int = 64
    run_tsne: bool = True
    run_umap: bool = False
    report_json_path: str = "eda_report.json"
    report_csv_path: str = "eda_report.csv"


class TransformSubset(Dataset):
    """Subset wrapper that applies its own transform per split."""

    def __init__(self, base_dataset: datasets.ImageFolder, indices: Sequence[int], transform=None):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        base_idx = self.indices[idx]
        image, label = self.base_dataset[base_idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_data_dir(config_path: str) -> str:
    env_path = os.getenv("PCOS_DATA_DIR")
    candidates = [
        env_path,
        config_path,
        os.path.join(os.getcwd(), "PCOS"),
        os.path.join(os.getcwd(), "data", "PCOS"),
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    raise FileNotFoundError(
        "PCOS data directory not found. Set PCOS_DATA_DIR or update Config.data_dir."
    )


def build_transforms(config: Config):
    train_tf = transforms.Compose(
        [
            transforms.Resize((config.img_size, config.img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomCrop(config.img_size, padding=4),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize((config.img_size, config.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std),
        ]
    )

    # Used for statistics/visualization before normalization
    stat_tf = transforms.Compose(
        [
            transforms.Resize((config.img_size, config.img_size)),
            transforms.ToTensor(),
        ]
    )

    return train_tf, val_tf, stat_tf


def split_indices(total_size: int, config: Config) -> Tuple[List[int], List[int], List[int]]:
    if not np.isclose(config.split_train + config.split_val + config.split_test, 1.0):
        raise ValueError("Train/val/test splits must sum to 1.0")

    train_size = int(total_size * config.split_train)
    val_size = int(total_size * config.split_val)
    test_size = total_size - train_size - val_size

    subset_objs = random_split(
        list(range(total_size)),
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(config.seed),
    )
    train_idx, val_idx, test_idx = [list(s.indices) for s in subset_objs]
    return train_idx, val_idx, test_idx


def class_counts_for_indices(targets: Sequence[int], indices: Sequence[int], num_classes: int) -> np.ndarray:
    subset_targets = np.array(targets)[list(indices)]
    return np.bincount(subset_targets, minlength=num_classes)


def extension_distribution(base_ds: datasets.ImageFolder, max_images: int = 5000) -> Dict[str, int]:
    ext_counts: Dict[str, int] = {}
    for path, _ in base_ds.samples[:max_images]:
        ext = os.path.splitext(path)[1].lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    return dict(sorted(ext_counts.items(), key=lambda kv: kv[1], reverse=True))


def print_split_analysis(
    class_names: Sequence[str],
    overall_counts: np.ndarray,
    train_counts: np.ndarray,
    val_counts: np.ndarray,
    test_counts: np.ndarray,
) -> None:
    total = int(overall_counts.sum())
    print("\nClass percentage analysis:")
    for i, class_name in enumerate(class_names):
        overall_pct = 100.0 * overall_counts[i] / max(1, total)
        train_pct = 100.0 * train_counts[i] / max(1, train_counts.sum())
        val_pct = 100.0 * val_counts[i] / max(1, val_counts.sum())
        test_pct = 100.0 * test_counts[i] / max(1, test_counts.sum())
        print(
            f"{class_name:<15} overall={overall_pct:6.2f}% "
            f"train={train_pct:6.2f}% val={val_pct:6.2f}% test={test_pct:6.2f}%"
        )

    if len(class_names) == 2:
        majority = int(np.argmax(overall_counts))
        minority = int(np.argmin(overall_counts))
        imb_ratio = overall_counts[majority] / max(1, overall_counts[minority])
        print(
            f"Imbalance ratio (majority/minority): {imb_ratio:.3f} "
            f"({class_names[majority]} vs {class_names[minority]})"
        )


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p.astype(np.float64), eps, None)
    q = np.clip(q.astype(np.float64), eps, None)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def print_split_distribution_drift(
    class_names: Sequence[str],
    train_counts: np.ndarray,
    val_counts: np.ndarray,
    test_counts: np.ndarray,
) -> Dict[str, object]:
    train_p = train_counts / np.clip(train_counts.sum(), 1, None)
    val_p = val_counts / np.clip(val_counts.sum(), 1, None)
    test_p = test_counts / np.clip(test_counts.sum(), 1, None)

    kl_val_train = kl_divergence(val_p, train_p)
    kl_test_train = kl_divergence(test_p, train_p)
    kl_test_val = kl_divergence(test_p, val_p)

    print("\nSplit stratification drift:")
    print(f"KL(val || train) : {kl_val_train:.6f}")
    print(f"KL(test || train): {kl_test_train:.6f}")
    print(f"KL(test || val)  : {kl_test_val:.6f}")

    per_class_drift = {}
    print("Per-class ratio drift (percentage points):")
    for i, class_name in enumerate(class_names):
        drift_val = float((val_p[i] - train_p[i]) * 100.0)
        drift_test = float((test_p[i] - train_p[i]) * 100.0)
        per_class_drift[class_name] = {
            "val_minus_train_pct_points": drift_val,
            "test_minus_train_pct_points": drift_test,
        }
        print(f"{class_name:<15} val-train={drift_val:+.3f}pp test-train={drift_test:+.3f}pp")

    return {
        "kl_val_train": kl_val_train,
        "kl_test_train": kl_test_train,
        "kl_test_val": kl_test_val,
        "per_class_ratio_drift_pct_points": per_class_drift,
    }


def build_weighted_sampler(targets: Sequence[int], indices: Sequence[int]) -> Tuple[WeightedRandomSampler, np.ndarray]:
    train_targets = np.array(targets)[list(indices)]
    class_counts = np.bincount(train_targets)
    class_weights = 1.0 / np.clip(class_counts, a_min=1, a_max=None)
    sample_weights = class_weights[train_targets]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler, class_weights


def print_sampler_analysis(
    class_names: Sequence[str],
    train_counts: np.ndarray,
    class_weights: np.ndarray,
) -> None:
    weighted_mass = train_counts * class_weights
    expected = weighted_mass / np.clip(weighted_mass.sum(), 1e-12, None)
    print("\nWeightedRandomSampler expected class probabilities:")
    for i, class_name in enumerate(class_names):
        print(
            f"{class_name:<15} expected={100.0 * expected[i]:6.2f}% "
            f"(count={int(train_counts[i])}, weight={class_weights[i]:.8f})"
        )
    if len(class_names) == 2:
        diff = abs(expected[0] - expected[1]) * 100.0
        print(f"Expected sampling balance gap: {diff:.2f}%")


def compute_dhash64(path: str, size: int = 8) -> int:
    try:
        resample = Image.Resampling.BILINEAR
    except AttributeError:  # pragma: no cover
        resample = Image.BILINEAR
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L").resize((size + 1, size), resample), dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return int(bits)


def hamming_distance_u64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def detect_duplicates_and_near_duplicates(
    base_ds: datasets.ImageFolder,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    max_images: int,
    hamming_threshold: int,
    prefix_bits: int,
    max_examples: int,
) -> Dict[str, object]:
    split_map = {}
    for idx in train_idx:
        split_map[int(idx)] = "train"
    for idx in val_idx:
        split_map[int(idx)] = "val"
    for idx in test_idx:
        split_map[int(idx)] = "test"

    candidate_indices = list(train_idx) + list(val_idx) + list(test_idx)
    candidate_indices = candidate_indices[:max_images]

    hash_records = []
    for idx in candidate_indices:
        path, label = base_ds.samples[idx]
        dh = compute_dhash64(path)
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        hash_records.append(
            {
                "idx": int(idx),
                "split": split_map[int(idx)],
                "label": int(label),
                "path": path,
                "dhash": dh,
                "md5": md5,
            }
        )

    # Exact duplicates by file hash across splits.
    md5_groups: Dict[str, List[Dict[str, object]]] = {}
    for rec in hash_records:
        md5_groups.setdefault(rec["md5"], []).append(rec)

    exact_cross_split = []
    for group in md5_groups.values():
        splits = sorted({g["split"] for g in group})
        if len(group) > 1 and len(splits) > 1:
            exact_cross_split.append(group)

    exact_examples = []
    for group in exact_cross_split[:max_examples]:
        exact_examples.append(
            [
                {
                    "split": g["split"],
                    "label": int(g["label"]),
                    "path": g["path"],
                }
                for g in group
            ]
        )

    # Near duplicates: compare val/test to train in shared prefix buckets.
    prefix_shift = max(0, 64 - prefix_bits)
    train_by_prefix: Dict[int, List[Dict[str, object]]] = {}
    for rec in hash_records:
        if rec["split"] == "train":
            prefix = rec["dhash"] >> prefix_shift if prefix_shift > 0 else rec["dhash"]
            train_by_prefix.setdefault(prefix, []).append(rec)

    near_pairs = []
    for rec in hash_records:
        if rec["split"] not in {"val", "test"}:
            continue
        prefix = rec["dhash"] >> prefix_shift if prefix_shift > 0 else rec["dhash"]
        for tr in train_by_prefix.get(prefix, []):
            hd = hamming_distance_u64(rec["dhash"], tr["dhash"])
            if hd <= hamming_threshold:
                near_pairs.append(
                    {
                        "query_split": rec["split"],
                        "query_label": int(rec["label"]),
                        "query_path": rec["path"],
                        "train_label": int(tr["label"]),
                        "train_path": tr["path"],
                        "hamming_distance": int(hd),
                    }
                )
                if len(near_pairs) >= max_examples:
                    break
        if len(near_pairs) >= max_examples:
            break

    print("\nDuplicate-leakage scan:")
    print(f"Hashed images scanned: {len(hash_records)}")
    print(f"Exact duplicate groups across splits: {len(exact_cross_split)}")
    print(f"Near-duplicate train-vs-(val/test) examples found: {len(near_pairs)}")
    if len(exact_cross_split) == 0 and len(near_pairs) == 0:
        print("Duplicate leakage risk: LOW based on this scan.")
    elif len(exact_cross_split) > 0:
        print("Duplicate leakage risk: HIGH (exact duplicates across splits found).")
    else:
        print("Duplicate leakage risk: MODERATE (near-duplicates found).")

    return {
        "images_scanned": len(hash_records),
        "exact_duplicate_groups_across_splits": len(exact_cross_split),
        "exact_duplicate_examples": exact_examples,
        "near_duplicate_examples": near_pairs,
        "near_duplicate_hamming_threshold": int(hamming_threshold),
        "near_duplicate_prefix_bits": int(prefix_bits),
    }


def check_split_overlap(train_idx: Sequence[int], val_idx: Sequence[int], test_idx: Sequence[int]) -> None:
    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    tv = len(train_set.intersection(val_set))
    tt = len(train_set.intersection(test_set))
    vt = len(val_set.intersection(test_set))
    print("\nSplit overlap check:")
    print(f"train & val : {tv}")
    print(f"train & test: {tt}")
    print(f"val & test  : {vt}")
    if tv == 0 and tt == 0 and vt == 0:
        print("Split leakage check: PASS")
    else:
        print("Split leakage check: FAIL")


def plot_sampler_balance(
    train_targets: np.ndarray,
    class_weights: np.ndarray,
    class_names: Sequence[str],
    sample_count: int = 5000,
) -> None:
    sample_weights = class_weights[train_targets]
    prob = sample_weights / sample_weights.sum()
    sampled_idx = np.random.choice(len(train_targets), size=min(sample_count, len(train_targets)), p=prob, replace=True)
    sampled_targets = train_targets[sampled_idx]

    orig_counts = np.bincount(train_targets, minlength=len(class_names))
    sampled_counts = np.bincount(sampled_targets, minlength=len(class_names))

    x = np.arange(len(class_names))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, orig_counts, width=width, label="Original train")
    plt.bar(x + width / 2, sampled_counts, width=width, label="Weighted sample")
    plt.xticks(x, class_names)
    plt.ylabel("Count")
    plt.title("Weighted Sampling Effect (class balancing)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def denormalize(image_tensor: torch.Tensor, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> np.ndarray:
    mean_t = torch.tensor(mean, dtype=image_tensor.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=image_tensor.dtype).view(3, 1, 1)
    image = image_tensor.detach().cpu() * std_t + mean_t
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return image


def plot_class_distribution(class_names: Sequence[str], split_counts: Dict[str, np.ndarray]) -> None:
    split_names = list(split_counts.keys())
    x = np.arange(len(class_names))
    width = 0.25

    plt.figure(figsize=(10, 5))
    for i, split_name in enumerate(split_names):
        plt.bar(x + (i - 1) * width, split_counts[split_name], width=width, label=split_name)

    plt.xticks(x, class_names)
    plt.ylabel("Number of images")
    plt.title("Class Distribution by Split")
    plt.legend()
    plt.tight_layout()
    plt.show()


def show_raw_samples_by_class(base_ds: datasets.ImageFolder, class_names: Sequence[str], samples_per_class: int = 3) -> None:
    targets = np.array(base_ds.targets)
    rows = len(class_names)
    cols = samples_per_class

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    if rows == 1:
        axes = np.array([axes])

    for class_idx, class_name in enumerate(class_names):
        class_indices = np.where(targets == class_idx)[0][:samples_per_class]
        for col_idx in range(cols):
            ax = axes[class_idx, col_idx]
            if col_idx < len(class_indices):
                image, label = base_ds[class_indices[col_idx]]
                ax.imshow(np.array(image))
                ax.set_title(f"{class_name} | y={label}")
            ax.axis("off")

    plt.suptitle("Raw Samples by Class", y=1.02)
    plt.tight_layout()
    plt.show()


def show_augmentation_preview(
    base_ds: datasets.ImageFolder,
    sample_index: int,
    train_tf,
    val_tf,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    n_aug: int = 4,
) -> None:
    raw_img, raw_label = base_ds[sample_index]

    fig, axes = plt.subplots(1, n_aug + 2, figsize=(3 * (n_aug + 2), 3))

    axes[0].imshow(np.array(raw_img))
    axes[0].set_title(f"Raw | y={raw_label}")
    axes[0].axis("off")

    val_img = val_tf(raw_img)
    axes[1].imshow(denormalize(val_img, mean, std))
    axes[1].set_title("Val transform")
    axes[1].axis("off")

    for i in range(n_aug):
        aug_img = train_tf(raw_img)
        axes[i + 2].imshow(denormalize(aug_img, mean, std))
        axes[i + 2].set_title(f"Train aug #{i+1}")
        axes[i + 2].axis("off")

    plt.suptitle("Preprocessing / Augmentation Preview", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_image_size_distribution(base_ds: datasets.ImageFolder, max_images: int = 500) -> None:
    widths, heights = [], []
    sample_paths = [p for p, _ in base_ds.samples[:max_images]]

    for path in sample_paths:
        with Image.open(path) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(widths, bins=20, color="steelblue", alpha=0.8)
    plt.title("Image Width Distribution")
    plt.xlabel("Width")
    plt.ylabel("Count")

    plt.subplot(1, 2, 2)
    plt.hist(heights, bins=20, color="darkorange", alpha=0.8)
    plt.title("Image Height Distribution")
    plt.xlabel("Height")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.show()


def compute_quality_metrics(
    base_ds: datasets.ImageFolder,
    indices: Sequence[int],
    max_images: int = 1000,
) -> Dict[int, Dict[str, List[float]]]:
    metrics: Dict[int, Dict[str, List[float]]] = {}
    use_indices = list(indices[: max_images if max_images > 0 else len(indices)])

    for idx in use_indices:
        path, label = base_ds.samples[idx]
        with Image.open(path) as img:
            gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
        brightness = float(gray.mean())
        contrast = float(gray.std())
        hist, _ = np.histogram(gray, bins=64, range=(0.0, 1.0))
        p = hist.astype(np.float64)
        p /= np.clip(p.sum(), 1e-8, None)
        entropy = float(-(p * np.log2(np.clip(p, 1e-12, None))).sum())
        grad_x = np.abs(np.diff(gray, axis=1)).mean()
        grad_y = np.abs(np.diff(gray, axis=0)).mean()
        edge_strength = float((grad_x + grad_y) / 2.0)

        if label not in metrics:
            metrics[label] = {
                "brightness": [],
                "contrast": [],
                "entropy": [],
                "edge_strength": [],
            }
        metrics[label]["brightness"].append(brightness)
        metrics[label]["contrast"].append(contrast)
        metrics[label]["entropy"].append(entropy)
        metrics[label]["edge_strength"].append(edge_strength)

    return metrics


def _basic_gray_metrics(gray: np.ndarray) -> Dict[str, float]:
    brightness = float(gray.mean())
    contrast = float(gray.std())
    hist, _ = np.histogram(gray, bins=64, range=(0.0, 1.0))
    p = hist.astype(np.float64)
    p /= np.clip(p.sum(), 1e-8, None)
    entropy = float(-(p * np.log2(np.clip(p, 1e-12, None))).sum())
    grad_x = np.abs(np.diff(gray, axis=1)).mean()
    grad_y = np.abs(np.diff(gray, axis=0)).mean()
    edge_strength = float((grad_x + grad_y) / 2.0)
    return {
        "brightness": brightness,
        "contrast": contrast,
        "entropy": entropy,
        "edge_strength": edge_strength,
    }


def _laplacian_variance(gray: np.ndarray) -> float:
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(lap))


def analyze_bad_quality_samples(
    base_ds: datasets.ImageFolder,
    indices: Sequence[int],
    top_k: int = 25,
) -> Dict[str, object]:
    records = []
    for idx in indices:
        path, label = base_ds.samples[idx]
        with Image.open(path) as img:
            gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
        m = _basic_gray_metrics(gray)
        blur_score = _laplacian_variance(gray)
        rec = {
            "idx": int(idx),
            "path": path,
            "label": int(label),
            "brightness": m["brightness"],
            "contrast": m["contrast"],
            "entropy": m["entropy"],
            "edge_strength": m["edge_strength"],
            "blur_score": blur_score,
        }
        records.append(rec)

    blur_values = np.array([r["blur_score"] for r in records], dtype=np.float64)
    blur_threshold = float(np.quantile(blur_values, 0.10))

    # Robust outlier score based on MAD-scaled z-values.
    metric_names = ["brightness", "contrast", "entropy", "edge_strength", "blur_score"]
    matrix = np.array([[r[m] for m in metric_names] for r in records], dtype=np.float64)
    med = np.median(matrix, axis=0)
    mad = np.median(np.abs(matrix - med), axis=0)
    mad = np.clip(mad, 1e-8, None)
    robust_z = np.abs(matrix - med) / (1.4826 * mad)
    outlier_score = robust_z.mean(axis=1)

    for i, r in enumerate(records):
        r["outlier_score"] = float(outlier_score[i])

    blurriest = sorted(records, key=lambda x: x["blur_score"])[:top_k]
    outliers = sorted(records, key=lambda x: x["outlier_score"], reverse=True)[:top_k]

    print("\nBad-quality sample analysis:")
    print(f"Train images scanned: {len(records)}")
    print(f"Blur score 10th-percentile threshold: {blur_threshold:.6f}")
    print(f"Potentially blurry images (<= threshold): {int((blur_values <= blur_threshold).sum())}")
    print(f"Top-{top_k} blurriest paths and scores:")
    for rec in blurriest[: min(8, len(blurriest))]:
        print(f"  blur={rec['blur_score']:.6f} | label={rec['label']} | {rec['path']}")

    print(f"Top-{top_k} statistical outliers:")
    for rec in outliers[: min(8, len(outliers))]:
        print(
            f"  outlier={rec['outlier_score']:.3f} blur={rec['blur_score']:.6f} "
            f"bright={rec['brightness']:.4f} | {rec['path']}"
        )

    return {
        "num_images_scanned": len(records),
        "blur_threshold_p10": blur_threshold,
        "num_blurry_at_p10": int((blur_values <= blur_threshold).sum()),
        "blurriest_samples": blurriest,
        "top_outlier_samples": outliers,
    }


def plot_quality_metrics_by_class(
    quality_metrics: Dict[int, Dict[str, List[float]]],
    class_names: Sequence[str],
) -> None:
    metric_names = ["brightness", "contrast", "entropy", "edge_strength"]
    fig, axes = plt.subplots(1, len(metric_names), figsize=(4 * len(metric_names), 4))

    for i, metric_name in enumerate(metric_names):
        data = [quality_metrics.get(c, {}).get(metric_name, []) for c in range(len(class_names))]
        axes[i].boxplot(data, tick_labels=class_names, showmeans=True)
        axes[i].set_title(metric_name.replace("_", " ").title())
        axes[i].tick_params(axis="x", rotation=15)

    plt.suptitle("Image Quality Metrics by Class")
    plt.tight_layout()
    plt.show()


def plot_intensity_histograms_by_class(
    base_ds: datasets.ImageFolder,
    class_names: Sequence[str],
    max_images: int = 1200,
) -> None:
    targets = np.array(base_ds.targets)
    per_class_hist = []

    for class_idx in range(len(class_names)):
        class_indices = np.where(targets == class_idx)[0][: max_images // max(1, len(class_names))]
        hist_acc = np.zeros(64, dtype=np.float64)
        for idx in class_indices:
            path, _ = base_ds.samples[idx]
            gray = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
            h, _ = np.histogram(gray, bins=64, range=(0.0, 1.0))
            hist_acc += h
        hist_acc = hist_acc / np.clip(hist_acc.sum(), 1e-8, None)
        per_class_hist.append(hist_acc)

    x = np.linspace(0, 1, 64, endpoint=False)
    plt.figure(figsize=(8, 4))
    for class_idx, hist_vals in enumerate(per_class_hist):
        plt.plot(x, hist_vals, label=class_names[class_idx], linewidth=2)
    plt.xlabel("Pixel intensity (grayscale)")
    plt.ylabel("Normalized frequency")
    plt.title("Class-wise Intensity Histograms")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_class_mean_images(
    base_ds: datasets.ImageFolder,
    class_names: Sequence[str],
    img_size: int = 224,
    max_per_class: int = 400,
) -> None:
    targets = np.array(base_ds.targets)
    fig, axes = plt.subplots(1, len(class_names), figsize=(4 * len(class_names), 4))
    if len(class_names) == 1:
        axes = [axes]

    for class_idx, class_name in enumerate(class_names):
        class_indices = np.where(targets == class_idx)[0][:max_per_class]
        stack = []
        for idx in class_indices:
            path, _ = base_ds.samples[idx]
            img = Image.open(path).convert("L").resize((img_size, img_size))
            stack.append(np.array(img, dtype=np.float32) / 255.0)
        mean_img = np.mean(np.stack(stack, axis=0), axis=0)
        axes[class_idx].imshow(mean_img, cmap="gray")
        axes[class_idx].set_title(f"Mean image: {class_name}")
        axes[class_idx].axis("off")

    plt.suptitle("Class-wise Mean Grayscale Images")
    plt.tight_layout()
    plt.show()


def show_edge_map_preview(base_ds: datasets.ImageFolder, class_names: Sequence[str], samples_per_class: int = 2) -> None:
    targets = np.array(base_ds.targets)
    rows = len(class_names)
    cols = samples_per_class * 2
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.8 * rows))
    if rows == 1:
        axes = np.array([axes])

    for class_idx, class_name in enumerate(class_names):
        idxs = np.where(targets == class_idx)[0][:samples_per_class]
        for j, idx in enumerate(idxs):
            path, _ = base_ds.samples[idx]
            gray = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
            gx = np.zeros_like(gray)
            gy = np.zeros_like(gray)
            gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
            gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
            edge = (gx + gy) / 2.0

            axes[class_idx, 2 * j].imshow(gray, cmap="gray")
            axes[class_idx, 2 * j].set_title(f"{class_name} raw")
            axes[class_idx, 2 * j].axis("off")

            axes[class_idx, 2 * j + 1].imshow(edge, cmap="magma")
            axes[class_idx, 2 * j + 1].set_title(f"{class_name} edge")
            axes[class_idx, 2 * j + 1].axis("off")

    plt.suptitle("Raw vs Edge-map Preview")
    plt.tight_layout()
    plt.show()


def summarize_quality_metrics(
    quality_metrics: Dict[int, Dict[str, List[float]]],
    class_names: Sequence[str],
) -> None:
    metric_names = ["brightness", "contrast", "entropy", "edge_strength"]
    print("\nQuality-metric summary by class (mean ± std):")
    for class_idx, class_name in enumerate(class_names):
        print(f"{class_name}:")
        for metric in metric_names:
            vals = np.array(quality_metrics.get(class_idx, {}).get(metric, []), dtype=np.float64)
            if vals.size == 0:
                print(f"  {metric:<12} n=0")
                continue
            print(f"  {metric:<12} {vals.mean():.4f} ± {vals.std(ddof=0):.4f} (n={vals.size})")

    if len(class_names) == 2:
        print("\nInter-class mean differences (class0 - class1):")
        for metric in metric_names:
            v0 = np.array(quality_metrics.get(0, {}).get(metric, []), dtype=np.float64)
            v1 = np.array(quality_metrics.get(1, {}).get(metric, []), dtype=np.float64)
            if v0.size and v1.size:
                print(f"  {metric:<12} {v0.mean() - v1.mean():+.4f}")


def print_normalization_analysis(
    est_mean: np.ndarray,
    est_std: np.ndarray,
    cfg_mean: Tuple[float, float, float],
    cfg_std: Tuple[float, float, float],
) -> Dict[str, object]:
    cfg_mean_np = np.array(cfg_mean, dtype=np.float64)
    cfg_std_np = np.array(cfg_std, dtype=np.float64)
    d_mean = est_mean - cfg_mean_np
    d_std = est_std - cfg_std_np
    print("\nNormalization analysis (estimated - configured):")
    print("Mean delta:", np.round(d_mean, 4))
    print("Std  delta:", np.round(d_std, 4))
    mean_ok = np.all(np.abs(d_mean) < 0.1)
    std_ok = np.all(np.abs(d_std) < 0.1)
    if mean_ok and std_ok:
        print("Configured normalization is reasonably close to dataset statistics.")
    else:
        print("Consider using dataset-specific mean/std for potentially better optimization later.")
    return {
        "estimated_mean": est_mean.tolist(),
        "estimated_std": est_std.tolist(),
        "configured_mean": cfg_mean_np.tolist(),
        "configured_std": cfg_std_np.tolist(),
        "mean_delta": d_mean.tolist(),
        "std_delta": d_std.tolist(),
        "reasonable_match": bool(mean_ok and std_ok),
    }


def estimate_channel_stats(
    base_ds: datasets.ImageFolder,
    indices: Sequence[int],
    stat_tf,
    max_images: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(indices) == 0:
        raise ValueError("No indices available for channel-stat computation.")

    use_indices = list(indices[: max_images if max_images > 0 else len(indices)])
    channel_sum = torch.zeros(3)
    channel_sum_sq = torch.zeros(3)
    total_pixels = 0

    for idx in use_indices:
        img, _ = base_ds[idx]
        x = stat_tf(img)  # [C, H, W], in [0,1]
        channel_sum += x.sum(dim=(1, 2))
        channel_sum_sq += (x ** 2).sum(dim=(1, 2))
        total_pixels += x.shape[1] * x.shape[2]

    mean = (channel_sum / total_pixels).numpy()
    std = torch.sqrt(channel_sum_sq / total_pixels - torch.tensor(mean) ** 2).numpy()
    return mean, std


def preview_loader_batch(
    loader: DataLoader,
    class_names: Sequence[str],
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    title: str,
    n_show: int = 8,
) -> None:
    batch_images, batch_labels = next(iter(loader))

    print(f"{title} batch tensor shape: {tuple(batch_images.shape)}")
    unique, counts = torch.unique(batch_labels, return_counts=True)
    print("Label counts in this batch:", {class_names[int(u)]: int(c) for u, c in zip(unique, counts)})

    n_show = min(n_show, len(batch_images))
    plt.figure(figsize=(2.5 * n_show, 3))
    for i in range(n_show):
        plt.subplot(1, n_show, i + 1)
        plt.imshow(denormalize(batch_images[i], mean, std))
        plt.title(class_names[int(batch_labels[i])])
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

    batch_mean = batch_images.mean(dim=(0, 2, 3)).cpu().numpy()
    batch_std = batch_images.std(dim=(0, 2, 3), unbiased=False).cpu().numpy()
    print(f"{title} normalized channel mean:", np.round(batch_mean, 4))
    print(f"{title} normalized channel std :", np.round(batch_std, 4))


def print_image_size_stats(base_ds: datasets.ImageFolder, max_images: int = 500) -> None:
    widths, heights = [], []
    for path, _ in base_ds.samples[:max_images]:
        with Image.open(path) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)

    w_np = np.array(widths, dtype=np.float64)
    h_np = np.array(heights, dtype=np.float64)
    print("\nImage size numeric summary:")
    print(
        f"Width  min={int(w_np.min())} max={int(w_np.max())} "
        f"mean={w_np.mean():.2f} median={np.median(w_np):.2f}"
    )
    print(
        f"Height min={int(h_np.min())} max={int(h_np.max())} "
        f"mean={h_np.mean():.2f} median={np.median(h_np):.2f}"
    )


def get_image_size_stats(base_ds: datasets.ImageFolder, max_images: int = 500) -> Dict[str, float]:
    widths, heights = [], []
    for path, _ in base_ds.samples[:max_images]:
        with Image.open(path) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)
    w_np = np.array(widths, dtype=np.float64)
    h_np = np.array(heights, dtype=np.float64)
    return {
        "num_images_scanned": int(len(w_np)),
        "width_min": float(w_np.min()),
        "width_max": float(w_np.max()),
        "width_mean": float(w_np.mean()),
        "width_median": float(np.median(w_np)),
        "height_min": float(h_np.min()),
        "height_max": float(h_np.max()),
        "height_mean": float(h_np.mean()),
        "height_median": float(np.median(h_np)),
    }


class _PathDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, object]], transform):
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(str(row["path"])) as img:
            x = self.transform(img.convert("RGB"))
        return x, int(row["label"]), str(row["split"])


def _build_feature_rows(
    base_ds: datasets.ImageFolder,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    max_images: int,
) -> List[Dict[str, object]]:
    rows = []
    for idx in train_idx:
        path, label = base_ds.samples[idx]
        rows.append({"path": path, "label": int(label), "split": "train"})
    for idx in val_idx:
        path, label = base_ds.samples[idx]
        rows.append({"path": path, "label": int(label), "split": "val"})
    for idx in test_idx:
        path, label = base_ds.samples[idx]
        rows.append({"path": path, "label": int(label), "split": "test"})

    if len(rows) > max_images:
        selected = np.random.choice(len(rows), size=max_images, replace=False)
        rows = [rows[i] for i in selected]
    return rows


def _scatter_embedding(
    emb: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    class_names: Sequence[str],
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for class_idx, class_name in enumerate(class_names):
        mask = labels == class_idx
        axes[0].scatter(emb[mask, 0], emb[mask, 1], s=8, alpha=0.6, label=class_name)
    axes[0].set_title(f"{title} - colored by class")
    axes[0].legend(markerscale=2)

    split_names = ["train", "val", "test"]
    markers = {"train": "o", "val": "s", "test": "^"}
    for split_name in split_names:
        mask = splits == split_name
        if mask.any():
            axes[1].scatter(emb[mask, 0], emb[mask, 1], s=8, alpha=0.6, marker=markers[split_name], label=split_name)
    axes[1].set_title(f"{title} - colored by split")
    axes[1].legend(markerscale=2)

    for ax in axes:
        ax.set_xlabel("dim-1")
        ax.set_ylabel("dim-2")
    plt.tight_layout()
    plt.show()


def run_feature_space_visualization(
    base_ds: datasets.ImageFolder,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    class_names: Sequence[str],
    config: Config,
    device: str,
) -> Dict[str, object]:
    if PCA is None or TSNE is None:
        print("\nFeature-space visualization skipped: sklearn not available.")
        return {"ran": False, "reason": "sklearn unavailable"}

    rows = _build_feature_rows(
        base_ds,
        train_idx,
        val_idx,
        test_idx,
        max_images=config.max_images_for_feature_viz,
    )
    print(f"\nFeature-space visualization images used: {len(rows)}")
    if len(rows) < 3:
        print("Feature-space visualization skipped: not enough images.")
        return {"ran": False, "reason": "not enough images"}

    pretrained_ok = True
    try:
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        feat_tf = weights.transforms()
    except Exception as e:
        pretrained_ok = False
        print(f"Pretrained weights unavailable, using random ResNet18 features. Reason: {e}")
        backbone = models.resnet18(weights=None)
        feat_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    model = torch.nn.Sequential(*list(backbone.children())[:-1]).to(device).eval()
    ds = _PathDataset(rows, feat_tf)
    loader = DataLoader(ds, batch_size=config.feature_batch_size, shuffle=False, num_workers=config.num_workers)

    feats, labels, splits = [], [], []
    with torch.no_grad():
        for x, y, s in loader:
            x = x.to(device)
            f = model(x).flatten(1).cpu().numpy()
            feats.append(f)
            labels.append(y.numpy())
            splits.extend(list(s))

    feat_np = np.concatenate(feats, axis=0)
    labels_np = np.concatenate(labels, axis=0)
    splits_np = np.array(splits)

    pca2 = PCA(n_components=2, random_state=config.seed)
    emb_pca = pca2.fit_transform(feat_np)
    _scatter_embedding(emb_pca, labels_np, splits_np, class_names, title="PCA (ResNet18 features)")
    print(f"PCA explained variance ratio: {np.round(pca2.explained_variance_ratio_, 4)}")

    emb_tsne = None
    if config.run_tsne:
        perplexity = max(5, min(30, (len(rows) - 1) // 3))
        tsne = TSNE(
            n_components=2,
            random_state=config.seed,
            init="pca",
            learning_rate="auto",
            perplexity=perplexity,
        )
        emb_tsne = tsne.fit_transform(feat_np)
        _scatter_embedding(emb_tsne, labels_np, splits_np, class_names, title="t-SNE (ResNet18 features)")

    umap_ran = False
    if config.run_umap:
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_components=2, random_state=config.seed)
            emb_umap = reducer.fit_transform(feat_np)
            _scatter_embedding(emb_umap, labels_np, splits_np, class_names, title="UMAP (ResNet18 features)")
            umap_ran = True
        except Exception as e:
            print(f"UMAP skipped: {e}")

    return {
        "ran": True,
        "pretrained_weights_loaded": pretrained_ok,
        "num_images_used": int(len(rows)),
        "feature_dim": int(feat_np.shape[1]),
        "pca_explained_variance_ratio": pca2.explained_variance_ratio_.tolist(),
        "tsne_ran": bool(config.run_tsne),
        "umap_ran": bool(umap_ran),
    }


def save_report(report: Dict[str, object], json_path: str, csv_path: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows = []
    for key, value in report.items():
        if isinstance(value, (dict, list)):
            rows.append({"key": key, "value": json.dumps(value, ensure_ascii=True)})
        else:
            rows.append({"key": key, "value": str(value)})

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "value"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved report JSON: {json_path}")
    print(f"Saved report CSV : {csv_path}")


def main() -> None:
    config = Config()
    seed_everything(config.seed)
    sns.set_theme(style="whitegrid")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    data_dir = resolve_data_dir(config.data_dir)
    print(f"Using data directory: {data_dir}")

    base_ds = datasets.ImageFolder(data_dir)
    class_names = base_ds.classes
    num_classes = len(class_names)

    print(f"Total images: {len(base_ds)}")
    print(f"Classes ({num_classes}): {class_names}")
    ext_stats = extension_distribution(base_ds, max_images=config.max_images_for_ext_stats)
    print("File extension distribution (sampled):", ext_stats)

    train_tf, val_tf, stat_tf = build_transforms(config)
    train_idx, val_idx, test_idx = split_indices(len(base_ds), config)
    check_split_overlap(train_idx, val_idx, test_idx)

    train_ds = TransformSubset(base_ds, train_idx, transform=train_tf)
    val_ds = TransformSubset(base_ds, val_idx, transform=val_tf)
    test_ds = TransformSubset(base_ds, test_idx, transform=val_tf)

    overall_counts = np.bincount(np.array(base_ds.targets), minlength=num_classes)
    train_counts = class_counts_for_indices(base_ds.targets, train_idx, num_classes)
    val_counts = class_counts_for_indices(base_ds.targets, val_idx, num_classes)
    test_counts = class_counts_for_indices(base_ds.targets, test_idx, num_classes)

    print("\nSplit sizes:")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    print("\nClass counts:")
    for i, class_name in enumerate(class_names):
        print(
            f"{class_name:<15} overall={int(overall_counts[i]):<4} "
            f"train={int(train_counts[i]):<4} val={int(val_counts[i]):<4} test={int(test_counts[i]):<4}"
        )
    print_split_analysis(class_names, overall_counts, train_counts, val_counts, test_counts)
    split_drift_report = print_split_distribution_drift(class_names, train_counts, val_counts, test_counts)

    sampler, class_weights = build_weighted_sampler(base_ds.targets, train_idx)
    print("\nClass weights used by WeightedRandomSampler:", class_weights)
    print_sampler_analysis(class_names, train_counts, class_weights)
    train_targets_np = np.array(base_ds.targets)[train_idx]

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    print("\nDataLoaders ready.")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")

    est_mean, est_std = estimate_channel_stats(
        base_ds,
        train_idx,
        stat_tf,
        max_images=config.max_images_for_stats,
    )
    print("\nEstimated train-channel mean (before normalization):", np.round(est_mean, 4))
    print("Estimated train-channel std  (before normalization):", np.round(est_std, 4))
    norm_report = print_normalization_analysis(est_mean, est_std, config.mean, config.std)

    split_counts = {
        "train": train_counts,
        "val": val_counts,
        "test": test_counts,
    }
    plot_class_distribution(class_names, split_counts)
    plot_sampler_balance(train_targets_np, class_weights, class_names, sample_count=5000)
    show_raw_samples_by_class(base_ds, class_names, samples_per_class=3)

    # Show preprocessing effects on one sample per class when possible.
    for class_idx in range(min(num_classes, 2)):
        sample_idx = int(np.where(np.array(base_ds.targets) == class_idx)[0][0])
        show_augmentation_preview(base_ds, sample_idx, train_tf, val_tf, config.mean, config.std, n_aug=4)

    plot_image_size_distribution(base_ds, max_images=config.max_images_for_size_eda)
    image_size_report = get_image_size_stats(base_ds, max_images=config.max_images_for_size_eda)
    print_image_size_stats(base_ds, max_images=config.max_images_for_size_eda)
    quality_metrics = compute_quality_metrics(
        base_ds,
        train_idx,
        max_images=config.max_images_for_quality_eda,
    )
    summarize_quality_metrics(quality_metrics, class_names)
    plot_quality_metrics_by_class(quality_metrics, class_names)
    plot_intensity_histograms_by_class(
        base_ds,
        class_names,
        max_images=config.max_images_for_intensity_hist,
    )
    plot_class_mean_images(base_ds, class_names, img_size=config.img_size, max_per_class=400)
    show_edge_map_preview(base_ds, class_names, samples_per_class=2)
    preview_loader_batch(train_loader, class_names, config.mean, config.std, title="Train loader", n_show=8)
    preview_loader_batch(val_loader, class_names, config.mean, config.std, title="Validation loader", n_show=8)

    duplicate_report = detect_duplicates_and_near_duplicates(
        base_ds=base_ds,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        max_images=config.max_images_for_dup_hash,
        hamming_threshold=config.near_dup_hamming_threshold,
        prefix_bits=config.near_dup_prefix_bits,
        max_examples=config.max_duplicate_examples,
    )
    bad_quality_report = analyze_bad_quality_samples(
        base_ds=base_ds,
        indices=train_idx,
        top_k=config.quality_bad_samples_top_k,
    )
    feature_space_report = run_feature_space_visualization(
        base_ds=base_ds,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        class_names=class_names,
        config=config,
        device=device,
    )

    report = {
        "data_dir": data_dir,
        "device": device,
        "num_images_total": int(len(base_ds)),
        "class_names": list(class_names),
        "split_sizes": {
            "train": int(len(train_ds)),
            "val": int(len(val_ds)),
            "test": int(len(test_ds)),
        },
        "class_counts": {
            "overall": {class_names[i]: int(overall_counts[i]) for i in range(num_classes)},
            "train": {class_names[i]: int(train_counts[i]) for i in range(num_classes)},
            "val": {class_names[i]: int(val_counts[i]) for i in range(num_classes)},
            "test": {class_names[i]: int(test_counts[i]) for i in range(num_classes)},
        },
        "split_drift": split_drift_report,
        "class_weights": {class_names[i]: float(class_weights[i]) for i in range(num_classes)},
        "estimated_channel_mean": est_mean.tolist(),
        "estimated_channel_std": est_std.tolist(),
        "normalization_analysis": norm_report,
        "file_extension_distribution_sampled": ext_stats,
        "image_size_summary": image_size_report,
        "quality_metrics_summary": {
            class_names[c]: {
                metric: {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n": int(len(vals)),
                }
                for metric, vals in quality_metrics.get(c, {}).items()
            }
            for c in range(num_classes)
        },
        "duplicate_leakage_scan": duplicate_report,
        "bad_quality_samples": bad_quality_report,
        "feature_space_analysis": feature_space_report,
    }
    save_report(report, config.report_json_path, config.report_csv_path)

    print("\nPreprocessing + EDA complete. No training was run.")


if __name__ == "__main__":
    main()
