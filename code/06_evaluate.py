#!/usr/bin/env python3
"""
06_evaluate.py — Evaluate U-Net on Bolivia in-domain test set & validation chips.

Publication-Quality Features (Tasks 2, 5, 6, 8):
  - Saves outputs/metrics/chip_metrics.csv.
  - Saves outputs/predictions/best_predictions.csv and outputs/predictions/worst_predictions.csv.
  - Computes 95% Bootstrap Confidence Intervals → outputs/metrics/metrics_with_ci.json and prints to console.
  - Generates outputs/figures/F10_calibration.png (Reliability Diagram + Confidence Histogram).
  - Saves probability maps (.npy) to outputs/predictions/probability_maps/ and color heatmaps/overlays (.png) to outputs/predictions/overlays/.
  - Saves outputs/metrics/dataset_summary.json.
  - Dual Reporting: Report A (all chips) vs Report B (chips >100 water pixels).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    read_chip_list,
    BASE_FILTERS, CHECKPOINT_DIR, FIGURES_DIR,
    IN_CHANNELS, METRICS_DIR, PRED_DIR, PROB_MAPS_DIR, OVERLAYS_DIR, DATA_DIR, OUTPUT_DIR,
)
from models.unet import CompactUNet
from metrics.confusion_metrics import all_metrics
from utils.data_loader import load_chip_arrays, normalize

DEVICE = (
    "cuda"  if torch.cuda.is_available() else
    "mps"   if torch.backends.mps.is_available() else
    "cpu"
)


def load_model_and_threshold(ckpt_path: Path) -> tuple[CompactUNet, np.ndarray, np.ndarray, float]:
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = CompactUNet(in_channels=IN_CHANNELS, base_filters=BASE_FILTERS).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    means = np.array(ckpt["means"], dtype=np.float32)
    stds  = np.array(ckpt["stds"],  dtype=np.float32)

    thresh_file = CHECKPOINT_DIR / "best_threshold.json"
    if thresh_file.exists():
        with open(thresh_file) as f:
            t_data = json.load(f)
            threshold = float(t_data.get("best_threshold", 0.50))
    else:
        threshold = float(ckpt.get("best_threshold", 0.50))

    print(f"  Loaded checkpoint epoch {ckpt['epoch']} (val IoU={ckpt['val_iou']:.4f}, T*={threshold:.2f})")
    return model, means, stds, threshold


@torch.no_grad()
def predict_chip(
    model: CompactUNet,
    npz_path: Path,
    means: np.ndarray,
    stds: np.ndarray,
    threshold: float = 0.50,
    patch_size: int = 256,
    stride: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats, label = load_chip_arrays(npz_path)
    _, H, W = feats.shape

    prob_map = np.zeros((H, W), dtype=np.float32)
    count    = np.zeros((H, W), dtype=np.float32)

    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            patch = feats[:, r:r+patch_size, c:c+patch_size]
            patch = normalize(patch, means, stds)
            t     = torch.from_numpy(patch).unsqueeze(0).to(DEVICE)
            p     = torch.sigmoid(model(t)).squeeze().cpu().numpy()
            prob_map[r:r+patch_size, c:c+patch_size] += p
            count[r:r+patch_size,    c:c+patch_size] += 1.0

    prob_map /= np.maximum(count, 1.0)
    pred_mask = (prob_map > threshold).astype(np.uint8)

    return prob_map, pred_mask, label


def compute_bootstrap_ci(chip_records: list[dict], n_bootstraps: int = 1000, seed: int = 42) -> dict:
    """Computes 95% bootstrap confidence intervals using chips as bootstrap units."""
    if not chip_records:
        return {}

    rng = np.random.default_rng(seed)
    n_chips = len(chip_records)

    metric_samples = {"iou": [], "f1": [], "precision": [], "recall": [], "overall_accuracy": [], "kappa": []}

    for _ in range(n_bootstraps):
        boot_idx = rng.choice(n_chips, size=n_chips, replace=True)
        boot_preds, boot_gts = [], []
        for idx in boot_idx:
            boot_preds.append(chip_records[idx]["pred_valid"])
            boot_gts.append(chip_records[idx]["gt_valid"])

        p_flat = np.concatenate(boot_preds)
        g_flat = np.concatenate(boot_gts)
        m = all_metrics(p_flat, g_flat)

        for k in metric_samples.keys():
            metric_samples[k].append(m[k])

    ci_results = {}
    for k, samples in metric_samples.items():
        arr = np.array(samples)
        mean_val = float(arr.mean())
        ci_lower = float(np.percentile(arr, 2.5))
        ci_upper = float(np.percentile(arr, 97.5))
        ci_results[k] = {
            "mean": round(mean_val, 4),
            "ci_95": [round(ci_lower, 4), round(ci_upper, 4)],
            "display": f"{mean_val:.4f} (95% CI: {ci_lower:.4f} – {ci_upper:.4f})"
        }

    return ci_results


def compute_calibration_metrics(probs: np.ndarray, gt: np.ndarray, n_bins: int = 10) -> tuple[float, float, list, list]:
    brier_score = float(np.mean((probs - gt) ** 2))
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs = [], []
    total_samples = len(gt)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (probs >= bin_lower) & (probs <= bin_upper) if i == n_bins - 1 else (probs >= bin_lower) & (probs < bin_upper)
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc  = float(np.mean(gt[in_bin]))
            bin_conf = float(np.mean(probs[in_bin]))
            bin_accs.append(bin_acc)
            bin_confs.append(bin_conf)
            ece += (bin_size / total_samples) * abs(bin_acc - bin_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append((bin_lower + bin_upper) / 2.0)

    return brier_score, float(ece), bin_accs, bin_confs


def plot_f10_calibration(probs_w: np.ndarray, probs_l: np.ndarray, bin_accs: list, bin_confs: list, ece: float, brier: float, opt_t: float, save_path: Path) -> None:
    """Save F10_calibration.png (Reliability Diagram + Confidence Histogram)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.linspace(0.05, 0.95, len(bin_accs))

    # Reliability Diagram
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax1.bar(bins, bin_accs, width=0.08, alpha=0.7, color="#1f77b4", edgecolor="black", label="Model Calibration")
    ax1.plot(bins, bin_confs, "r-o", linewidth=2, label="Bin Confidence")
    ax1.set_xlabel("Predicted Confidence", fontsize=10)
    ax1.set_ylabel("Empirical Accuracy", fontsize=10)
    ax1.set_title(f"Reliability Diagram (ECE={ece:.4f}, Brier={brier:.4f})", fontsize=11, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Confidence Histogram
    ax2.hist(probs_w, bins=50, range=(0, 1), density=True, color="#1f77b4", alpha=0.6, label="Water Pixels")
    ax2.hist(probs_l, bins=50, range=(0, 1), density=True, color="#ff7f0e", alpha=0.6, label="Land Pixels")
    ax2.axvline(opt_t, color="red", linestyle="--", linewidth=2, label=f"Selected T* = {opt_t:.2f}")
    ax2.set_xlabel("Predicted Water Probability", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.set_title("Probability Confidence Distribution", fontsize=11, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()


def save_probability_maps_and_heatmaps(ex: dict, prefix: str = "val") -> None:
    """Task 2 & 7: Save raw prob array, prediction_probability heatmap, and prediction_overlay."""
    chip_id = ex["chip_name"]
    prob    = ex["prob"]
    vv      = ex["vv_db"]

    # 1. Raw probability numpy array
    np.save(PROB_MAPS_DIR / f"prob_{chip_id}.npy", prob)

    # 2. Color heatmap (prediction_probability.png)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Water Probability")
    ax.set_title(f"Prediction Probability — {chip_id}", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(OVERLAYS_DIR / f"prediction_probability_{chip_id}.png", dpi=150)
    plt.close()

    # 3. Probability overlay on VV (prediction_overlay.png)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(vv, cmap="gray")
    ax.imshow(prob, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    ax.set_title(f"Prediction Overlay — {chip_id}", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(OVERLAYS_DIR / f"prediction_overlay_{chip_id}.png", dpi=150)
    plt.close()


def evaluate_chip_list(model, chip_paths, means, stds, threshold, split_name="test"):
    all_pred, all_gt, all_probs_w, all_probs_l = [], [], [], []
    per_chip_stats = []
    chip_examples = []
    chip_records = []

    for chip_path in chip_paths:
        if not chip_path.exists(): continue

        prob_map, pred_mask, label = predict_chip(model, chip_path, means, stds, threshold=threshold)

        valid = (label != 255)
        gt_valid   = label[valid]
        pred_valid = pred_mask[valid]
        prob_valid = prob_map[valid]

        m = all_metrics(pred_valid, gt_valid)
        w_px  = int(np.sum(gt_valid == 1))
        l_px  = int(np.sum(gt_valid == 0))
        w_pct = (w_px / max(w_px + l_px, 1)) * 100.0

        stat = {
            "chip_name":      chip_path.stem,
            "split":          split_name,
            "water_pixels":   w_px,
            "land_pixels":    l_px,
            "water_pct":      round(w_pct, 2),
            "iou":            round(m["iou"], 4),
            "precision":      round(m["precision"], 4),
            "recall":         round(m["recall"], 4),
            "f1":             round(m["f1"], 4),
            "accuracy":       round(m["overall_accuracy"], 4),
            "threshold_used": threshold,
        }
        per_chip_stats.append(stat)

        chip_records.append({
            "chip_name":  chip_path.stem,
            "pred_valid": pred_valid,
            "gt_valid":   gt_valid,
        })

        all_pred.append(pred_valid)
        all_gt.append(gt_valid)
        all_probs_w.append(prob_valid[gt_valid == 1])
        all_probs_l.append(prob_valid[gt_valid == 0])

        feats, _ = load_chip_arrays(chip_path)
        chip_examples.append({
            "chip_name": chip_path.stem,
            "vv_db":     feats[0],
            "gt":        label,
            "pred":      pred_mask,
            "prob":      prob_map,
            "iou":       m["iou"],
        })

    pred_flat = np.concatenate(all_pred) if all_pred else np.array([])
    gt_flat   = np.concatenate(all_gt)   if all_gt   else np.array([])
    pw_flat   = np.concatenate(all_probs_w) if all_probs_w else np.array([])
    pl_flat   = np.concatenate(all_probs_l) if all_probs_l else np.array([])

    overall_m = all_metrics(pred_flat, gt_flat)
    return overall_m, per_chip_stats, chip_examples, pw_flat, pl_flat, chip_records


def generate_csv_reports(all_stats: list[dict]):
    sorted_stats = sorted(all_stats, key=lambda x: x["iou"], reverse=True)
    fields = ["chip_name", "split", "water_pixels", "land_pixels", "water_pct", "iou", "precision", "recall", "f1", "accuracy", "threshold_used"]

    # 1. Full chip_metrics.csv
    with open(METRICS_DIR / "chip_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted_stats)

    # 2. Top 10 Best predictions (outputs/predictions/best_predictions.csv)
    with open(PRED_DIR / "best_predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted_stats[:10])

    # 3. Bottom 10 Worst predictions (outputs/predictions/worst_predictions.csv)
    with open(PRED_DIR / "worst_predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted_stats[-10:])

    print(f"  Saved CSV reports → {METRICS_DIR / 'chip_metrics.csv'} and {PRED_DIR}")


def generate_dataset_summary(train_chips, val_chips, test_chips, xdomain_chips):
    summary = {
        "num_train_chips":      len(train_chips),
        "num_val_chips":        len(val_chips),
        "num_test_chips":       len(test_chips),
        "num_xdomain_chips":    len(xdomain_chips),
        "total_chips":          len(train_chips) + len(val_chips) + len(test_chips) + len(xdomain_chips),
        "average_chip_size":    "512 x 512 pixels",
        "spatial_resolution":   "10 meters",
        "num_channels":         IN_CHANNELS,
        "feature_names":        ["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM_contrast"],
    }
    with open(METRICS_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved dataset summary → {METRICS_DIR / 'dataset_summary.json'}")


def main() -> None:
    ckpt_path = CHECKPOINT_DIR / "best_iou.pth"
    if not ckpt_path.exists():
        ckpt_path = CHECKPOINT_DIR / "best_model.pth"
    if not ckpt_path.exists():
        print("[ERROR] Checkpoint not found. Run 05_train.py first.")
        return

    splits_dir  = DATA_DIR / "splits"
    train_chips = read_chip_list((splits_dir / "train_chips.txt"))
    val_chips   = read_chip_list((splits_dir / "val_chips.txt"))
    test_chips  = read_chip_list((splits_dir / "test_chips.txt"))
    india_chips = read_chip_list((splits_dir / "xdomain_chips.txt"))

    model, means, stds, opt_threshold = load_model_and_threshold(ckpt_path)

    generate_dataset_summary(train_chips, val_chips, test_chips, india_chips)

    print(f"\n{'='*60}")
    print(f"  Validation Chips Analysis ({len(val_chips)} chips)")
    print(f"{'='*60}")
    val_m, val_stats, val_examples, val_pw, val_pl, _ = evaluate_chip_list(model, val_chips, means, stds, opt_threshold, split_name="validation")
    for s in val_stats:
        print(f"  - {s['chip_name']:28s} water={s['water_pixels']:6,d} ({s['water_pct']:4.1f}%)  IoU={s['iou']:.4f}  Prec={s['precision']:.4f}  Rec={s['recall']:.4f}")

    print(f"\n{'='*60}")
    print(f"  In-Domain Test Set Analysis — Bolivia ({len(test_chips)} chips)")
    print(f"{'='*60}")
    test_m_all, test_stats_all, test_examples_all, test_pw, test_pl, test_records = evaluate_chip_list(model, test_chips, means, stds, opt_threshold, split_name="test")

    filtered_test_chips = [cp for cp, st in zip(test_chips, test_stats_all) if st["water_pixels"] > 100]
    test_m_filt, test_stats_filt, _, _, _, _ = evaluate_chip_list(model, filtered_test_chips, means, stds, opt_threshold, split_name="test_gt100")

    print("\n  ──────────────────────────────────────────────────────────")
    print("  REPORT A: All Test Chips Included (Bolivia)")
    print("  ──────────────────────────────────────────────────────────")
    for k, v in test_m_all.items():
        if k != "confusion_matrix": print(f"  {k:20s}: {v}")

    print("\n  ──────────────────────────────────────────────────────────")
    print(f"  REPORT B: Only Chips with >100 Water Pixels ({len(filtered_test_chips)} chips)")
    print("  ──────────────────────────────────────────────────────────")
    for k, v in test_m_filt.items():
        if k != "confusion_matrix": print(f"  {k:20s}: {v}")

    generate_csv_reports(val_stats + test_stats_all)

    # Item 8: Bootstrap 95% Confidence Intervals Console Output & JSON
    ci_metrics = compute_bootstrap_ci(test_records, n_bootstraps=1000, seed=42)
    with open(METRICS_DIR / "metrics_with_ci.json", "w") as f:
        json.dump(ci_metrics, f, indent=2)

    print("\n  ──────────────────────────────────────────────────────────")
    print("  95% Bootstrap Confidence Intervals (Bolivia Test)")
    print("  ──────────────────────────────────────────────────────────")
    for k, info in ci_metrics.items():
        print(f"  {k:20s}: {info['display']}")

    brier, ece, bin_accs, bin_confs = compute_calibration_metrics(np.concatenate([test_pw, test_pl]), np.concatenate([np.ones_like(test_pw), np.zeros_like(test_pl)]))
    plot_f10_calibration(test_pw, test_pl, bin_accs, bin_confs, ece, brier, opt_threshold, FIGURES_DIR / "F10_calibration.png")
    print(f"  Saved F10 Calibration Plot    → {FIGURES_DIR / 'F10_calibration.png'}")

    val_sorted  = sorted(val_examples, key=lambda x: x["iou"], reverse=True)
    test_sorted = sorted(test_examples_all, key=lambda x: x["iou"], reverse=True)

    if val_sorted:
        save_probability_maps_and_heatmaps(val_sorted[0], "val_best")
        save_probability_maps_and_heatmaps(val_sorted[-1], "val_worst")
    if test_sorted:
        save_probability_maps_and_heatmaps(test_sorted[0], "test_best")
        save_probability_maps_and_heatmaps(test_sorted[-1], "test_worst")

    metrics_out = {
        "domain":           "Bolivia (in-domain held-out test)",
        "threshold_used":   opt_threshold,
        "overall_accuracy": test_m_all["overall_accuracy"],
        "iou":              test_m_all["iou"],
        "kappa":            test_m_all["kappa"],
        "f1":               test_m_all["f1"],
        "precision":        test_m_all["precision"],
        "recall":           test_m_all["recall"],
        "confusion_matrix": test_m_all["confusion_matrix"],
        "calibration": {
            "brier_score": round(brier, 4),
            "ece":         round(ece, 4),
        },
        "report_A_all_chips":            test_m_all,
        "report_B_chips_gt_100_water_px": test_m_filt,
        "metrics_with_ci":               ci_metrics,
        "validation_per_chip":           val_stats,
        "test_per_chip":                 test_stats_all,
    }
    with open(METRICS_DIR / "in_domain_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    print(f"\n  All evaluation metrics & plots generated → {FIGURES_DIR}")


if __name__ == "__main__":
    main()
