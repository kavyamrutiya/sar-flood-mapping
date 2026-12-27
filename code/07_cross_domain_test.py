#!/usr/bin/env python3
"""
07_cross_domain_test.py — Cross-domain stress test on India chips.

Publication-Quality Features (Tasks 1, 4, 6, 7, 11):
  - Complete comparison table: Bolivia vs India, Abs Drop, % Drop.
  - Grouped bar chart with error bars (μ ± σ) for F8_domain_shift_analysis.png.
  - Generates F6_prediction_gallery.png (Bolivia Best/Worst & India Best/Worst 4-panel figures).
  - Calculated failure analysis with exact pixel counts and percentages.
  - Saves raw probability maps (.npy) to outputs/predictions/probability_maps/ and color heatmaps/overlays (.png) to outputs/predictions/overlays/.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    read_chip_list,
    BASE_FILTERS, CHECKPOINT_DIR, FIGURES_DIR,
    IN_CHANNELS, METRICS_DIR, PRED_DIR, PROB_MAPS_DIR, OVERLAYS_DIR, DATA_DIR,
)
from models.unet import CompactUNet
from metrics.confusion_metrics import all_metrics
from utils.data_loader import load_chip_arrays, normalize

DEVICE = (
    "cuda"  if torch.cuda.is_available() else
    "mps"   if torch.backends.mps.is_available() else
    "cpu"
)


def load_model_fn(ckpt_path: Path):
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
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
def predict_chip_fn(model, npz_path, means, stds, threshold=0.50, patch_size=256, stride=256):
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


def save_probability_maps_and_heatmaps(ex: dict, prefix: str = "india") -> None:
    chip_id = ex["chip_name"]
    prob    = ex["prob"]
    vv      = ex["vv_db"]

    np.save(PROB_MAPS_DIR / f"prob_{chip_id}.npy", prob)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Water Probability")
    ax.set_title(f"Prediction Probability — {chip_id}", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(OVERLAYS_DIR / f"prediction_probability_{chip_id}.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(vv, cmap="gray")
    ax.imshow(prob, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    ax.set_title(f"Prediction Overlay — {chip_id}", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(OVERLAYS_DIR / f"prediction_overlay_{chip_id}.png", dpi=150)
    plt.close()


def _load_in_domain_metrics() -> dict | None:
    path = METRICS_DIR / "in_domain_metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def compute_jsd(p_samples: np.ndarray, q_samples: np.ndarray, bins: int = 100) -> float:
    min_v = min(p_samples.min(), q_samples.min())
    max_v = max(p_samples.max(), q_samples.max())
    p_hist, _ = np.histogram(p_samples, bins=bins, range=(min_v, max_v), density=True)
    q_hist, _ = np.histogram(q_samples, bins=bins, range=(min_v, max_v), density=True)

    p_prob = p_hist / max(p_hist.sum(), 1e-10) + 1e-10
    q_prob = q_hist / max(q_hist.sum(), 1e-10) + 1e-10

    m_prob = 0.5 * (p_prob + q_prob)
    kl_p_m = np.sum(p_prob * np.log(p_prob / m_prob))
    kl_q_m = np.sum(q_prob * np.log(q_prob / m_prob))
    return float(0.5 * (kl_p_m + kl_q_m))


def compute_domain_shift(bolivia_chips: list[Path], india_chips: list[Path]) -> dict:
    ch_names = ["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM_contrast"]
    bolivia_data = [[] for _ in range(5)]
    india_data   = [[] for _ in range(5)]

    for cp in bolivia_chips:
        if not cp.exists(): continue
        feats, _ = load_chip_arrays(cp)
        for ch in range(5): bolivia_data[ch].append(feats[ch].ravel())

    for cp in india_chips:
        if not cp.exists(): continue
        feats, _ = load_chip_arrays(cp)
        for ch in range(5): india_data[ch].append(feats[ch].ravel())

    shift_stats = {}
    for ch in range(5):
        b_arr = np.concatenate(bolivia_data[ch]) if bolivia_data[ch] else np.array([0.0])
        i_arr = np.concatenate(india_data[ch])   if india_data[ch]   else np.array([0.0])

        jsd  = compute_jsd(b_arr, i_arr)
        wass = float(wasserstein_distance(b_arr, i_arr))

        shift_stats[ch_names[ch]] = {
            "jsd":                  round(jsd, 4),
            "wasserstein_distance": round(wass, 4),
            "bolivia_mean":         round(float(b_arr.mean()), 4),
            "india_mean":           round(float(i_arr.mean()), 4),
            "bolivia_std":          round(float(b_arr.std()), 4),
            "india_std":            round(float(i_arr.std()), 4),
        }

    return shift_stats


def plot_improved_domain_shift_figure(shift_stats: dict, save_path: Path) -> None:
    channels = list(shift_stats.keys())
    b_means = [shift_stats[ch]["bolivia_mean"] for ch in channels]
    b_stds  = [shift_stats[ch]["bolivia_std"]  for ch in channels]
    i_means = [shift_stats[ch]["india_mean"]   for ch in channels]
    i_stds  = [shift_stats[ch]["india_std"]    for ch in channels]

    x = np.arange(len(channels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width/2, b_means, width, yerr=b_stds, capsize=5, label="Bolivia (In-Domain)", color="#42A5F5", edgecolor="black")
    ax.bar(x + width/2, i_means, width, yerr=i_stds, capsize=5, label="India (Cross-Domain)", color="#EF5350", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(channels, fontsize=10)
    ax.set_ylabel("Feature Value (Mean ± Std)", fontsize=10)
    ax.set_title("Feature Channel Domain Shift Comparison (Bolivia vs India)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()


def plot_f6_prediction_gallery(bolivia_best, bolivia_worst, india_best, india_worst, save_path: Path) -> None:
    gallery_items = [
        ("Bolivia Best",  bolivia_best),
        ("Bolivia Worst", bolivia_worst),
        ("India Best",    india_best),
        ("India Worst",   india_worst),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))

    for i, (title, ex) in enumerate(gallery_items):
        if ex is None:
            for j in range(4): axes[i, j].axis("off")
            continue

        vv   = ex["vv_db"]
        gt   = ex["gt"]
        pred = ex["pred"]
        chip = ex["chip_name"]
        iou  = ex.get("iou", 0.0)

        # 1. VV
        axes[i, 0].imshow(vv, cmap="gray")
        axes[i, 0].set_title(f"{title}: {chip} (VV)", fontsize=9, fontweight="bold")
        axes[i, 0].axis("off")

        # 2. GT
        axes[i, 1].imshow(gt, cmap="Blues", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground Truth", fontsize=9)
        axes[i, 1].axis("off")

        # 3. Pred
        axes[i, 2].imshow(pred, cmap="Blues", vmin=0, vmax=1)
        axes[i, 2].set_title(f"Prediction (IoU={iou:.3f})", fontsize=9)
        axes[i, 2].axis("off")

        # 4. Error Map
        error_img = np.zeros((*gt.shape, 3), dtype=np.float32)
        valid = (gt != 255)
        tp = (pred == 1) & (gt == 1) & valid
        fp = (pred == 1) & (gt == 0) & valid
        fn = (pred == 0) & (gt == 1) & valid

        error_img[tp] = [0.0, 0.8, 0.2]  # Green
        error_img[fp] = [0.9, 0.1, 0.1]  # Red
        error_img[fn] = [0.1, 0.4, 0.9]  # Blue

        axes[i, 3].imshow(error_img)
        axes[i, 3].set_title("Error Map (G:TP, R:FP, B:FN)", fontsize=9)
        axes[i, 3].axis("off")

    fig.suptitle("F6: Prediction Gallery (In-Domain Bolivia vs Cross-Domain India)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()


def main() -> None:
    ckpt_path = CHECKPOINT_DIR / "best_iou.pth"
    if not ckpt_path.exists():
        ckpt_path = CHECKPOINT_DIR / "best_model.pth"
    if not ckpt_path.exists():
        print("[ERROR] Checkpoint not found. Run 05_train.py first.")
        return

    splits_dir   = DATA_DIR / "splits"
    xdomain_file = splits_dir / "xdomain_chips.txt"
    bolivia_file = splits_dir / "train_chips.txt"
    if not xdomain_file.exists():
        print("[ERROR] xdomain_chips.txt not found. Run 04_dataset_split.py first.")
        return

    xdomain_chips = read_chip_list(xdomain_file)
    bolivia_chips = read_chip_list(bolivia_file)

    print(f"\n{'='*60}")
    print(f"  Cross-Domain Test — India ({len(xdomain_chips)} chips, no retraining)")
    print(f"{'='*60}")

    model, means, stds, opt_threshold = load_model_fn(ckpt_path)

    all_pred, all_gt = [], []
    all_probs, all_tp_probs, all_fp_probs, all_fn_probs, all_tn_probs = [], [], [], [], []
    chip_examples = []

    for chip_path in xdomain_chips:
        if not chip_path.exists():
            continue

        prob_map, pred_mask, label = predict_chip_fn(model, chip_path, means, stds, threshold=opt_threshold)

        valid = (label != 255)
        gt_v   = label[valid]
        pred_v = pred_mask[valid]
        prob_v = prob_map[valid]

        all_pred.append(pred_v)
        all_gt.append(gt_v)
        all_probs.append(prob_v)

        tp = (pred_v == 1) & (gt_v == 1)
        fp = (pred_v == 1) & (gt_v == 0)
        fn = (pred_v == 0) & (gt_v == 1)
        tn = (pred_v == 0) & (gt_v == 0)

        if tp.any(): all_tp_probs.append(prob_v[tp])
        if fp.any(): all_fp_probs.append(prob_v[fp])
        if fn.any(): all_fn_probs.append(prob_v[fn])
        if tn.any(): all_tn_probs.append(prob_v[tn])

        m = all_metrics(pred_v, gt_v)
        feats, _ = load_chip_arrays(chip_path)
        chip_examples.append({
            "chip_name": chip_path.stem,
            "vv_db":     feats[0],
            "gt":        label,
            "pred":      pred_mask,
            "prob":      prob_map,
            "iou":       m["iou"],
        })

    pred_flat = np.concatenate(all_pred)
    gt_flat   = np.concatenate(all_gt)

    xdomain_metrics = all_metrics(pred_flat, gt_flat)
    in_domain       = _load_in_domain_metrics()

    print("\n  ───────────────────────────────────────────────────────────────────")
    print(f"  {'Metric':20s}  {'Bolivia (in-dom)':18s}  {'India (x-dom)':16s}  {'Abs Drop':10s}  {'% Drop':8s}")
    print("  ───────────────────────────────────────────────────────────────────")

    drop_dict = {}
    pct_drop_dict = {}

    for metric_name in ["overall_accuracy", "iou", "kappa", "f1", "precision", "recall"]:
        in_val = float('nan')
        if in_domain:
            if metric_name in in_domain:
                in_val = float(in_domain[metric_name])
            elif "report_A_all_chips" in in_domain and metric_name in in_domain["report_A_all_chips"]:
                in_val = float(in_domain["report_A_all_chips"][metric_name])
        x_val = xdomain_metrics.get(metric_name, float('nan'))
        drop    = (in_val - x_val) if (not np.isnan(in_val) and not np.isnan(x_val)) else float('nan')
        pct_d   = (drop / max(in_val, 1e-6) * 100.0) if (not np.isnan(drop) and in_val > 0) else float('nan')

        drop_dict[metric_name]     = round(float(drop), 4) if not np.isnan(drop) else None
        pct_drop_dict[metric_name] = round(float(pct_d), 2) if not np.isnan(pct_d) else None

        in_str = f"{in_val:.4f}" if not np.isnan(in_val) else "N/A"
        x_str  = f"{x_val:.4f}"  if not np.isnan(x_val)  else "N/A"
        d_str  = f"{drop:+.4f}"  if not np.isnan(drop)   else "N/A"
        p_str  = f"{pct_d:.1f}%" if not np.isnan(pct_d)  else "N/A"
        print(f"  {metric_name:20s}  {in_str:>18s}  {x_str:>16s}  {d_str:>10s}  {p_str:>8s}")

    print("  ───────────────────────────────────────────────────────────────────")

    cm = xdomain_metrics["confusion_matrix"]
    tn_cnt, fp_cnt, fn_cnt, tp_cnt = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    total_px = max(tn_cnt + fp_cnt + fn_cnt + tp_cnt, 1)

    mean_tp_conf = float(np.concatenate(all_tp_probs).mean()) if all_tp_probs else 0.0
    mean_fp_conf = float(np.concatenate(all_fp_probs).mean()) if all_fp_probs else 0.0
    mean_fn_conf = float(np.concatenate(all_fn_probs).mean()) if all_fn_probs else 0.0
    mean_tn_conf = float(np.concatenate(all_tn_probs).mean()) if all_tn_probs else 0.0

    failure_analysis_computed = {
        "true_negatives":  {"count": tn_cnt, "pct": round(tn_cnt/total_px*100, 2), "mean_confidence": round(mean_tn_conf, 4)},
        "false_positives": {"count": fp_cnt, "pct": round(fp_cnt/total_px*100, 2), "mean_confidence": round(mean_fp_conf, 4)},
        "false_negatives": {"count": fn_cnt, "pct": round(fn_cnt/total_px*100, 2), "mean_confidence": round(mean_fn_conf, 4)},
        "true_positives":  {"count": tp_cnt, "pct": round(tp_cnt/total_px*100, 2), "mean_confidence": round(mean_tp_conf, 4)},
    }

    domain_shift_stats = compute_domain_shift(bolivia_chips, xdomain_chips)
    with open(METRICS_DIR / "domain_shift_analysis.json", "w") as f:
        json.dump(domain_shift_stats, f, indent=2)

    plot_improved_domain_shift_figure(domain_shift_stats, FIGURES_DIR / "F8_domain_shift_analysis.png")

    chip_examples_sorted = sorted(chip_examples, key=lambda x: x["iou"], reverse=True)
    if chip_examples_sorted:
        save_probability_maps_and_heatmaps(chip_examples_sorted[0], "india_best")
        save_probability_maps_and_heatmaps(chip_examples_sorted[-1], "india_worst")

    bolivia_best, bolivia_worst = None, None
    if in_domain and "test_per_chip" in in_domain:
        test_chips_list = in_domain["test_per_chip"]
        sorted_b = sorted(test_chips_list, key=lambda x: x["iou"], reverse=True)
        if sorted_b:
            b_best_path  = DATA_DIR / "preprocessed" / f"{sorted_b[0]['chip_name']}.npz"
            b_worst_path = DATA_DIR / "preprocessed" / f"{sorted_b[-1]['chip_name']}.npz"
            if b_best_path.exists():
                prob_b, pred_b, gt_b = predict_chip_fn(model, b_best_path, means, stds, threshold=opt_threshold)
                feats_b, _ = load_chip_arrays(b_best_path)
                bolivia_best = {"chip_name": sorted_b[0]['chip_name'], "vv_db": feats_b[0], "gt": gt_b, "pred": pred_b, "iou": sorted_b[0]['iou']}
            if b_worst_path.exists():
                prob_w, pred_w, gt_w = predict_chip_fn(model, b_worst_path, means, stds, threshold=opt_threshold)
                feats_w, _ = load_chip_arrays(b_worst_path)
                bolivia_worst = {"chip_name": sorted_b[-1]['chip_name'], "vv_db": feats_w[0], "gt": gt_w, "pred": pred_w, "iou": sorted_b[-1]['iou']}

    india_best  = chip_examples_sorted[0] if chip_examples_sorted else None
    india_worst = chip_examples_sorted[-1] if chip_examples_sorted else None

    plot_f6_prediction_gallery(bolivia_best, bolivia_worst, india_best, india_worst, FIGURES_DIR / "F6_prediction_gallery.png")

    summary_out = {
        "threshold_used":              opt_threshold,
        "in_domain_bolivia":           in_domain,
        "cross_domain_india":          {"domain": "India (cross-domain)", **xdomain_metrics},
        "metric_drop_absolute":        drop_dict,
        "metric_drop_percentage":      pct_drop_dict,
        "failure_analysis":            failure_analysis_computed,
        "domain_shift_summary":        domain_shift_stats,
    }

    out_json = METRICS_DIR / "metrics_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_out, f, indent=2)

    print(f"\n  Combined metrics & summary → {out_json}")
    print("  Cross-domain test complete.")


if __name__ == "__main__":
    main()
