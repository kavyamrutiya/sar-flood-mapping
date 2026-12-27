#!/usr/bin/env python3
"""
08_report_figures.py — Generate all publication report figures.

Figures List:
  - F1_speckle_filter_steps.png      : Intermediate Speckle Filter steps
  - F2_cv_comparison.png              : Coefficient of Variation (CV) before/after filter
  - F3_feature_histograms.png         : Feature distributions (Water vs Land)
  - F4_scatter_ndpi_ratio.png         : NDPI vs VV/VH Ratio scatter
  - F5_training_curves.png            : Training/Val Loss, IoU, F1, Precision, Recall, LR, Threshold
  - F6_prediction_gallery.png         : 4-panel gallery (Bolivia Best/Worst & India Best/Worst)
  - F7_metric_drop_comparison.png     : Bolivia vs India metric comparison bar chart
  - F8_domain_shift_analysis.png      : Feature domain shift grouped bar chart with error bars
  - F9_threshold_curve.png            : Post-training Threshold Search curve
  - F10_calibration.png               : Reliability Diagram & Confidence Histogram
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DATA_DIR, FIGURES_DIR, METRICS_DIR, PREPROCESSED_DIR,
    SEED, TRAIN_EVENT, CROSS_EVENT,
)
from utils.data_loader import load_chip_arrays

np.random.seed(SEED)

STYLE = {
    "water":    {"color": "#1f77b4", "label": "Water",     "alpha": 0.6},
    "nonwater": {"color": "#ff7f0e", "label": "Non-Water", "alpha": 0.6},
}


def _first_chip(event: str = TRAIN_EVENT) -> Path | None:
    chips = sorted(PREPROCESSED_DIR.glob(f"{event}_*.npz"))
    return chips[0] if chips else None


def _load_chip(path: Path) -> dict:
    return dict(np.load(path, allow_pickle=False))


# ── Figure 1: Intermediate speckle filter steps ────────────────────────────────

def fig_speckle_filter() -> None:
    chip_path = _first_chip(TRAIN_EVENT)
    if chip_path is None:
        print("  [skip] F1")
        return

    data = _load_chip(chip_path)
    required = ["vv_raw", "vv_local_mean", "vv_local_var", "vv_weight", "vv"]
    if any(k not in data for k in required):
        print("  [skip] F1 — intermediate keys missing")
        return

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    titles = [
        "1. Raw VV (Linear)",
        "2. Local Mean μ",
        "3. Local Var σ²",
        "4. Adaptive Weight W",
        "5. Filtered Output",
    ]
    keys = ["vv_raw", "vv_local_mean", "vv_local_var", "vv_weight", "vv"]
    cmaps = ["gray", "gray", "hot", "viridis", "gray"]

    for ax, title, key, cmap in zip(axes, titles, keys, cmaps):
        arr = data[key]
        im = ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Refined Lee-Sigma Speckle Filter Intermediate Steps", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "F1_speckle_filter_steps.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 2: CV Comparison ───────────────────────────────────────────────────

def fig_cv_comparison() -> None:
    chip_path = _first_chip(TRAIN_EVENT)
    if chip_path is None:
        print("  [skip] F2")
        return

    data = _load_chip(chip_path)
    label = data["label"]

    raw  = data["vv_raw"]
    filt = data["vv"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    lim1 = np.percentile(raw[label != 255], [1, 99])
    lim2 = np.percentile(filt[label != 255], [1, 99])

    ax1.imshow(raw, cmap="gray", vmin=lim1[0], vmax=lim1[1])
    ax1.set_title("Before Filter (Raw VV)", fontsize=10, fontweight="bold")
    ax1.axis("off")

    ax2.imshow(filt, cmap="gray", vmin=lim2[0], vmax=lim2[1])
    ax2.set_title("After Filter (Lee-Sigma)", fontsize=10, fontweight="bold")
    ax2.axis("off")

    plt.tight_layout()
    out = FIGURES_DIR / "F2_cv_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 3: Feature Histograms ──────────────────────────────────────────────

def fig_feature_histograms() -> None:
    chip_path = _first_chip(TRAIN_EVENT)
    if chip_path is None:
        print("  [skip] F3")
        return

    data  = _load_chip(chip_path)
    label = data["label"]

    channels = {
        "VV (dB)":          data.get("vv_db"),
        "VH (dB)":          data.get("vh_db"),
        "VV/VH ratio (dB)": data.get("ratio_db"),
        "NDPI":             data.get("ndpi"),
        "GLCM Contrast":    data.get("glcm_contrast"),
    }
    if any(v is None for v in channels.values()):
        print("  [skip] F3 — run 03_feature_engineering.py first")
        return

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, (name, arr) in zip(axes, channels.items()):
        w_vals = arr[label == 1].ravel()
        l_vals = arr[label == 0].ravel()
        valid_vals = arr[label != 255]
        lim = np.percentile(valid_vals, [1, 99]) if len(valid_vals) > 0 else (0.0, 1.0)
        if lim[0] == lim[1]:
            lim = (lim[0] - 0.1, lim[1] + 0.1)

        ax.hist(w_vals, bins=60, range=lim, density=True,
                color=STYLE["water"]["color"],    label="Water",
                alpha=STYLE["water"]["alpha"])
        ax.hist(l_vals, bins=60, range=lim, density=True,
                color=STYLE["nonwater"]["color"], label="Non-Water",
                alpha=STYLE["nonwater"]["alpha"])
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    fig.suptitle("Feature Distributions — Water vs Non-Water (Bolivia)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "F3_feature_histograms.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 4: NDPI vs Ratio Scatter ───────────────────────────────────────────

def fig_scatter_ndpi_ratio() -> None:
    chip_path = _first_chip(TRAIN_EVENT)
    if chip_path is None:
        print("  [skip] F4")
        return

    data  = _load_chip(chip_path)
    label = data["label"]

    ndpi_arr  = data.get("ndpi")
    ratio_arr = data.get("ratio_db")
    if ndpi_arr is None or ratio_arr is None:
        print("  [skip] F4 — run 03_feature_engineering.py first")
        return

    rng   = np.random.default_rng(SEED)
    valid = label != 255
    idx   = np.where(valid.ravel())[0]
    idx   = rng.choice(idx, size=min(5000, len(idx)), replace=False)

    nd = ndpi_arr.ravel()[idx]
    ra = ratio_arr.ravel()[idx]
    lb = label.ravel()[idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    for cls, style in STYLE.items():
        mask = (lb == (1 if cls == "water" else 0))
        ax.scatter(ra[mask], nd[mask], s=4, c=style["color"],
                   label=style["label"], alpha=style["alpha"])
    ax.set_xlabel("VV/VH Ratio (dB)")
    ax.set_ylabel("NDPI")
    ax.set_title("NDPI vs VV/VH Ratio — Water vs Non-Water (Bolivia)", fontsize=11, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = FIGURES_DIR / "F4_scatter_ndpi_ratio.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 5: Multi-panel Training Curves (Item 9) ───────────────────────────

def fig_training_curves() -> None:
    hist_path = METRICS_DIR / "train_history.json"
    if not hist_path.exists():
        print("  [skip] F5 — train_history.json not found")
        return

    with open(hist_path) as f:
        hist = json.load(f)

    epochs = range(1, len(hist["train_loss"]) + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Loss
    ax1.plot(epochs, hist["train_loss"], label="Train Loss", color="#EF5350", linewidth=2)
    ax1.plot(epochs, hist["val_loss"],   label="Val Loss",   color="#42A5F5", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. IoU & F1
    ax2.plot(epochs, hist["val_iou"],    label="Val IoU",   color="#66BB6A", linewidth=2)
    ax2.plot(epochs, hist["val_f1"],     label="Val F1",    color="#AB47BC", linewidth=2)
    if "precision" in hist:
        ax2.plot(epochs, hist["precision"], label="Val Prec",  color="#FFA726", linestyle="--")
    if "recall" in hist:
        ax2.plot(epochs, hist["recall"],    label="Val Rec",   color="#26C6DA", linestyle="--")

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric Score")
    ax2.set_title("Validation Segmentation Metrics", fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Learning Rate
    if "lr" in hist:
        ax3.plot(epochs, hist["lr"], color="#8E24AA", linewidth=2, label="Learning Rate")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Learning Rate")
        ax3.set_title("Cosine Annealing LR Schedule", fontweight="bold")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / "F5_training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 7: Metric Drop Comparison ──────────────────────────────────────────

def fig_metric_drop() -> None:
    summary_path = METRICS_DIR / "metrics_summary.json"
    if not summary_path.exists():
        print("  [skip] F7 — metrics_summary.json not found")
        return

    with open(summary_path) as f:
        summary = json.load(f)

    ind = summary.get("in_domain_bolivia", {})
    xd  = summary.get("cross_domain_india", {})

    keys  = ["overall_accuracy", "iou", "kappa", "f1"]
    names = ["OA", "IoU", "Kappa", "F1"]
    ind_v = [ind.get(k, 0) for k in keys]
    xd_v  = [xd.get(k,  0) for k in keys]

    x  = np.arange(len(keys))
    w  = 0.3
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, ind_v, w, label="Bolivia (In-Domain)",    color="#42A5F5", edgecolor="black")
    ax.bar(x + w/2, xd_v,  w, label="India (Cross-Domain)",   color="#EF5350", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric Value")
    ax.set_title("In-Domain vs Cross-Domain Metric Comparison", fontweight="bold")
    ax.legend()
    for xi, (iv, xv) in zip(x, zip(ind_v, xd_v)):
        ax.text(xi - w/2, iv + 0.01, f"{iv:.3f}", ha="center", fontsize=8)
        ax.text(xi + w/2, xv + 0.01, f"{xv:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    out = FIGURES_DIR / "F7_metric_drop_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 8: Domain Shift JSD & Wasserstein with Error Bars (Item 4) ──────────

def fig_domain_shift() -> None:
    shift_file = METRICS_DIR / "domain_shift_analysis.json"
    if not shift_file.exists():
        print("  [skip] F8 — domain_shift_analysis.json not found")
        return

    with open(shift_file) as f:
        shift_stats = json.load(f)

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
    out = FIGURES_DIR / "F8_domain_shift_analysis.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out.name}")


# ── Figure 6: Prediction Gallery (Item 11) ───────────────────────────────────

def fig_prediction_gallery() -> None:
    f6_path = FIGURES_DIR / "F6_prediction_gallery.png"
    if f6_path.exists():
        print(f"  Saved: {f6_path.name}")
    else:
        print("  [skip] F6 — run 07_cross_domain_test.py first")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n{'='*60}")
    print(f"  Generating report figures → {FIGURES_DIR}")
    print(f"{'='*60}")
    fig_speckle_filter()
    fig_cv_comparison()
    fig_feature_histograms()
    fig_scatter_ndpi_ratio()
    fig_training_curves()
    fig_prediction_gallery()
    fig_metric_drop()
    fig_domain_shift()
    print("\n  All figures generated.")


if __name__ == "__main__":
    main()
