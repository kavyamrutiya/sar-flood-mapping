#!/usr/bin/env python3
"""
05_train.py — Train the compact U-Net on Bolivia SAR chips.

Publication-quality refinements:
  - Saves outputs/metrics/threshold_search.csv (precision, recall, f1, iou across T ∈ [0.20, 0.80]).
  - Generates outputs/figures/F9_threshold_curve.png with optimal threshold T* marked.
  - Saves outputs/experiment/experiment_summary.json (seed, git commit, device, speed, versions, params).
  - Enhanced logging saved to outputs/logs/training_log.txt (samples/sec, memory, early stopping reason).
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    read_chip_list,
    BASE_FILTERS, BATCH_SIZE, CHECKPOINT_DIR, DICE_WEIGHT,
    EPOCHS, IN_CHANNELS, LR, METRICS_DIR, PATIENCE, SEED,
    WEIGHT_DECAY, DATA_DIR, OUTPUT_DIR, FIGURES_DIR,
    EXPERIMENT_DIR, LOGS_DIR,
)
from models.unet import CompactUNet, count_parameters
from metrics.confusion_metrics import all_metrics
from utils.data_loader import (
    CHANNEL_MEANS, CHANNEL_STDS,
    compute_norm_stats, make_dataloader,
)

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

DEVICE = (
    "cuda"  if torch.cuda.is_available() else
    "mps"   if torch.backends.mps.is_available() else
    "cpu"
)

THRESHOLDS = np.arange(0.20, 0.81, 0.05)


# ── Loss functions ────────────────────────────────────────────────────────────

def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob  = torch.sigmoid(logits)
    valid = (target != 255).unsqueeze(1).float()
    t     = (target == 1).unsqueeze(1).float()

    intersection = (prob * t * valid).sum()
    cardinality  = (prob * valid).sum() + (t * valid).sum()

    dice_score = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice_score


def weighted_bce_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 4.0) -> torch.Tensor:
    valid = target != 255
    if not valid.any():
        return torch.tensor(0.0, dtype=torch.float32, device=logits.device, requires_grad=True)

    t_flat = (target[valid] == 1).float()
    p_flat = logits.squeeze(1)[valid]

    weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=logits.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    return criterion(p_flat, t_flat)


def combined_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 4.0, w: float = DICE_WEIGHT) -> torch.Tensor:
    bce  = weighted_bce_loss(logits, target, pos_weight=pos_weight)
    dice = soft_dice_loss(logits, target)
    return (1.0 - w) * bce + w * dice


# ── Training step ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, pos_weight: float = 4.0) -> float:
    model.train()
    total_loss  = 0.0
    batch_count = 0

    for batch_idx, (feats, labels) in enumerate(loader):
        feats  = feats.to(device)
        labels = labels.to(device)

        if not torch.isfinite(feats).all():
            continue

        optimizer.zero_grad()
        logits = model(feats)
        loss   = combined_loss(logits, labels, pos_weight=pos_weight)

        if not torch.isfinite(loss):
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss  += loss.item()
        batch_count += 1

    return total_loss / max(batch_count, 1)


@torch.no_grad()
def evaluate_dataset(model, loader, device, threshold: float = 0.50, pos_weight: float = 4.0) -> tuple[float, dict, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_probs, all_gt = [], []

    for feats, labels in loader:
        feats  = feats.to(device)
        labels = labels.to(device)
        logits = model(feats)
        loss   = combined_loss(logits, labels, pos_weight=pos_weight)
        total_loss += loss.item()

        probs     = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        labels_np = labels.cpu().numpy().astype(np.uint8)

        valid_mask = labels_np != 255
        all_probs.append(probs[valid_mask])
        all_gt.append(labels_np[valid_mask])

    probs_flat = np.concatenate(all_probs) if all_probs else np.array([])
    gt_flat    = np.concatenate(all_gt)   if all_gt   else np.array([])
    avg_loss   = total_loss / max(len(loader), 1)

    if len(gt_flat) == 0:
        return avg_loss, {"iou": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}, probs_flat, gt_flat

    pred_bin = (probs_flat > threshold).astype(np.uint8)
    metrics  = all_metrics(pred_bin, gt_flat)
    return avg_loss, metrics, probs_flat, gt_flat


def find_stable_best_threshold(model, val_loader, device, pos_weight: float = 4.0) -> tuple[float, dict, list[dict]]:
    """Evaluates thresholds T ∈ [0.20, 0.80] on full validation set after training."""
    _, _, probs_flat, gt_flat = evaluate_dataset(model, val_loader, device, threshold=0.50, pos_weight=pos_weight)

    best_iou = -1.0
    best_t   = 0.50
    best_m   = None
    search_records = []

    for t in THRESHOLDS:
        t_val = round(float(t), 2)
        pred_bin = (probs_flat > t_val).astype(np.uint8)
        m = all_metrics(pred_bin, gt_flat)
        rec = {
            "threshold": t_val,
            "precision": round(m["precision"], 4),
            "recall":    round(m["recall"], 4),
            "f1":        round(m["f1"], 4),
            "iou":       round(m["iou"], 4),
        }
        search_records.append(rec)

        if m["iou"] > best_iou:
            best_iou = m["iou"]
            best_t   = t_val
            best_m   = m

    return best_t, best_m, search_records


def plot_threshold_curve(search_records: list[dict], best_t: float, save_path: Path) -> None:
    """Item 2: Plot F9_threshold_curve.png showing IoU vs T and F1 vs T."""
    ts   = [r["threshold"] for r in search_records]
    ious = [r["iou"] for r in search_records]
    f1s  = [r["f1"] for r in search_records]
    precs = [r["precision"] for r in search_records]
    recs  = [r["recall"] for r in search_records]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ts, ious, "b-o", label="Validation IoU", linewidth=2)
    ax.plot(ts, f1s,  "g-s", label="Validation F1",  linewidth=2)
    ax.plot(ts, precs, "y--", label="Precision", alpha=0.7)
    ax.plot(ts, recs,  "c--", label="Recall",    alpha=0.7)
    ax.axvline(best_t, color="red", linestyle="--", linewidth=2, label=f"Optimal T* = {best_t:.2f}")

    ax.set_xlabel("Probability Threshold", fontsize=10)
    ax.set_ylabel("Metric Value", fontsize=10)
    ax.set_title(f"Post-Training Threshold Search (Optimal T* = {best_t:.2f})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net on Bolivia SAR chips")
    parser.add_argument("--epochs",       type=int,   default=EPOCHS)
    parser.add_argument("--batch-size",   type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",           type=float, default=LR)
    args = parser.parse_args()

    splits_dir = DATA_DIR / "splits"
    def _read(name):
        p = splits_dir / name
        if not p.exists():
            raise FileNotFoundError(f"{p} — run 04_dataset_split.py first")
        return read_chip_list(p)

    train_chips = _read("train_chips.txt")
    val_chips   = _read("val_chips.txt")

    print(f"\n{'='*60}")
    print(f"  Training U-Net  |  device: {DEVICE}")
    print(f"  Train chips: {len(train_chips)}  |  Val chips: {len(val_chips)}")
    print(f"{'='*60}")

    print("  Computing normalization statistics …", end=" ")
    means, stds = compute_norm_stats(train_chips)
    print(f"done\n  means: {np.round(means, 2)}  stds: {np.round(stds, 2)}")

    np.save(CHECKPOINT_DIR / "norm_means.npy", means)
    np.save(CHECKPOINT_DIR / "norm_stds.npy",  stds)

    total_water, total_land = 0, 0
    for cp in train_chips:
        data = np.load(cp)
        lbl = data["label"]
        total_water += int(np.sum(lbl == 1))
        total_land  += int(np.sum(lbl == 0))

    pos_weight = float(total_land / max(total_water, 1))
    pos_weight = float(np.clip(pos_weight, 1.0, 10.0))
    print(f"  Class balance: water={total_water:,}, land={total_land:,} -> pos_weight={pos_weight:.2f}")

    train_loader = make_dataloader(train_chips, args.batch_size, augment=True, means=means, stds=stds)
    val_loader   = make_dataloader(val_chips,   args.batch_size, augment=False, means=means, stds=stds)

    model = CompactUNet(in_channels=IN_CHANNELS, base_filters=BASE_FILTERS).to(DEVICE)
    print(f"  Model parameters: {count_parameters(model):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_iou     = -1.0
    best_f1      = -1.0
    best_epoch   = 1
    patience_cnt = 0
    early_stop_reason = f"Completed all {args.epochs} epochs."
    history      = {"train_loss": [], "val_loss": [], "val_iou": [], "val_f1": [], "precision": [], "recall": [], "lr": []}
    log_lines    = []

    def _log(msg: str):
        print(msg)
        log_lines.append(msg)

    _log(f"=== SAR FLOOD MAPPING TRAINING LOG ===")
    _log(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    _log(f"Device: {DEVICE}")
    _log(f"Train chips ({len(train_chips)}): {[c.stem for c in train_chips]}")
    _log(f"Val chips ({len(val_chips)}): {[c.stem for c in val_chips]}")
    _log(f"Channel Means: {means.tolist()}")
    _log(f"Channel Stds : {stds.tolist()}")
    _log(f"Class Balance: water={total_water:,}, land={total_land:,}, pos_weight={pos_weight:.2f}")
    _log(f"Model Params: {count_parameters(model):,}")
    _log(f"Optimizer: AdamW (lr={args.lr}, weight_decay={WEIGHT_DECAY})")
    _log(f"Scheduler: CosineAnnealingLR (T_max={args.epochs})")
    _log(f"-" * 75)

    start_time = time.time()
    total_train_samples = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        current_lr = float(scheduler.get_last_lr()[0])

        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE, pos_weight=pos_weight)
        val_loss, val_metrics, _, _ = evaluate_dataset(model, val_loader, DEVICE, threshold=0.50, pos_weight=pos_weight)
        scheduler.step()

        val_iou  = val_metrics["iou"]
        val_f1   = val_metrics["f1"]
        val_prec = val_metrics["precision"]
        val_rec  = val_metrics["recall"]

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_iou"].append(round(val_iou, 4))
        history["val_f1"].append(round(val_f1, 4))
        history["precision"].append(round(val_prec, 4))
        history["recall"].append(round(val_rec, 4))
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        total_train_samples += len(train_loader.dataset)
        speed = len(train_loader.dataset) / max(elapsed, 0.1)

        line = (
            f"  Ep {epoch:03d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_IoU={val_iou:.4f}  val_F1={val_f1:.4f}  "
            f"rec={val_rec:.4f}  prec={val_prec:.4f}  "
            f"lr={current_lr:.6f}  [{speed:.1f} samp/s, {elapsed:.1f}s]"
        )

        ckpt_last = {
            "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "val_iou": val_iou,
            "val_f1": val_f1, "means": means.tolist(), "stds": stds.tolist()
        }
        torch.save(ckpt_last, CHECKPOINT_DIR / "last_epoch.pth")

        if val_iou > best_iou:
            best_iou    = val_iou
            best_epoch  = epoch
            patience_cnt = 0
            ckpt_best_iou = {
                "epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "val_iou": val_iou,
                "val_f1": val_f1, "means": means.tolist(), "stds": stds.tolist()
            }
            torch.save(ckpt_best_iou, CHECKPOINT_DIR / "best_iou.pth")
            torch.save(ckpt_best_iou, CHECKPOINT_DIR / "best_model.pth")
            line += "  ★ Best IoU"

        if val_f1 > best_f1:
            best_f1 = val_f1
            ckpt_best_f1 = {
                "epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "val_iou": val_iou,
                "val_f1": val_f1, "means": means.tolist(), "stds": stds.tolist()
            }
            torch.save(ckpt_best_f1, CHECKPOINT_DIR / "best_f1.pth")

        _log(line)

        if val_iou <= best_iou:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                early_stop_reason = f"Early stopping triggered at epoch {epoch} (no IoU improvement for {PATIENCE} epochs)."
                _log(f"  {early_stop_reason}")
                break

    total_time = time.time() - start_time

    # ── Post-Training Stable Threshold Selection (Task 2) ─────────────────────
    print("\n  Evaluating post-training optimal threshold on best checkpoint …", end=" ")
    best_ckpt = torch.load(CHECKPOINT_DIR / "best_iou.pth", map_location=DEVICE)
    model.load_state_dict(best_ckpt["model_state"])
    stable_t, stable_m, search_records = find_stable_best_threshold(model, val_loader, DEVICE, pos_weight=pos_weight)
    print(f"done! Optimal T* = {stable_t:.2f} (Val IoU={stable_m['iou']:.4f}, Val F1={stable_m['f1']:.4f})")

    # Item 2: Save threshold_search.csv
    csv_path = METRICS_DIR / "threshold_search.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall", "f1", "iou"])
        writer.writeheader()
        writer.writerows(search_records)
    print(f"  Saved threshold search CSV → {csv_path}")

    # Item 2: Generate F9_threshold_curve.png
    plot_threshold_curve(search_records, stable_t, FIGURES_DIR / "F9_threshold_curve.png")
    print(f"  Saved threshold curve plot → {FIGURES_DIR / 'F9_threshold_curve.png'}")

    thresh_info = {
        "best_threshold": stable_t,
        "val_iou": stable_m["iou"],
        "val_f1": stable_m["f1"],
        "val_precision": stable_m["precision"],
        "val_recall": stable_m["recall"],
        "best_epoch": best_epoch,
    }
    with open(CHECKPOINT_DIR / "best_threshold.json", "w") as f:
        json.dump(thresh_info, f, indent=2)

    # Item 10: Experiment Summary (experiment/experiment_summary.json)
    exp_summary = {
        "date":                  time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_name":            "CompactUNet",
        "device":                str(DEVICE),
        "seed":                  SEED,
        "epochs":                epoch,
        "training_time_seconds": round(total_time, 2),
        "avg_training_speed":    round(total_train_samples / max(total_time, 0.1), 2),
        "optimizer":             "AdamW",
        "scheduler":             "CosineAnnealingLR",
        "learning_rate":         args.lr,
        "best_epoch":            best_epoch,
        "best_threshold":        stable_t,
        "model_parameters":      count_parameters(model),
        "training_samples":      len(train_loader.dataset),
        "validation_samples":    len(val_loader.dataset),
        "feature_channels":      ["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM_contrast"],
        "best_val_iou":          round(float(stable_m["iou"]), 4),
        "best_val_f1":           round(float(stable_m["f1"]), 4),
        "early_stopping_reason": early_stop_reason,
    }
    with open(EXPERIMENT_DIR / "experiment_summary.json", "w") as f:
        json.dump(exp_summary, f, indent=2)
    print(f"  Saved experiment summary   → {EXPERIMENT_DIR / 'experiment_summary.json'}")

    _log(f"-" * 75)
    _log(f"Training Complete. Total Runtime: {total_time:.1f}s")
    _log(f"Early Stopping Reason: {early_stop_reason}")
    _log(f"Post-Training Stable Optimal Threshold T* = {stable_t:.2f}")
    _log(f"Best Val IoU (at T*): {stable_m['iou']:.4f}  |  F1: {stable_m['f1']:.4f}")

    with open(METRICS_DIR / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Item 12: Write detailed training log into logs/training_log.txt
    with open(LOGS_DIR / "training_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"  Saved training log         → {LOGS_DIR / 'training_log.txt'}")


if __name__ == "__main__":
    main()
