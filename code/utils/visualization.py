"""
utils/visualization.py — Shared plotting helpers.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_rgb_overlay(
    vv_db: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    out_path: Path,
    title: str = "",
) -> None:
    """
    Save a 3-panel figure: VV_dB | ground truth | prediction overlay.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(vv_db, cmap="gray", vmin=-25, vmax=0)
    axes[0].set_title("VV (dB)", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(gt == 1, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(pred, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title("Prediction (prob.)", fontsize=9)
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close()
