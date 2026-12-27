#!/usr/bin/env python3
"""
03_feature_engineering.py — Compute derived SAR features for each chip.

Three derived features are computed beyond raw calibrated backscatter:

  1. VV/VH ratio (dB difference):
       VV_dB - VH_dB. High ratio -> low cross-pol -> water/specular surface.

  2. Normalized Difference Polarisation Index:
       NDPI = (VV_linear - VH_linear) / (VV_linear + VH_linear).
       Normalises absolute power; high -> specular (water), low/neg -> volume (veg/urban).

  3. Stable GLCM Contrast (5x5 sliding window local variance on 32-level quantized normalized image):
       Water is texturally smooth (low contrast), urban/crop has high spatial contrast.
       Bounded strictly in [0.0, 0.25] to prevent instability across global datasets.

Outputs are saved in NPZ files in data/sen1floods11/preprocessed/.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, SEED, TRAIN_EVENT, CROSS_EVENT
from filters.speckle_filter import linear_to_db

np.random.seed(SEED)

PREPROCESSED_DIR = DATA_DIR / "preprocessed"


def vv_vh_ratio_db(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    """VV/VH ratio in dB = VV_dB - VH_dB."""
    return (vv_db - vh_db).astype(np.float32)


def ndpi(vv_linear: np.ndarray, vh_linear: np.ndarray) -> np.ndarray:
    """Normalized Difference Polarisation Index = (VV - VH) / (VV + VH)."""
    denom = vv_linear + vh_linear + 1e-8
    index = (vv_linear - vh_linear) / denom
    return np.clip(index, -1.0, 1.0).astype(np.float32)


def glcm_contrast_approx(
    vv_db: np.ndarray,
    window: int = 5,
    n_levels: int = 32,
) -> np.ndarray:
    """
    Stable local GLCM contrast approximation.
    Quantizes intensity to n_levels gray levels in [0, 1] per chip,
    then computes 5x5 sliding window local variance.
    Bounded strictly in [0.0, 0.25], preventing division by zero or explosive std.
    """
    # 1. Robust min-max normalize per chip to [0, 1]
    p1, p99 = np.percentile(vv_db, [1, 99])
    denom = max(p99 - p1, 1e-5)
    vv_norm = np.clip((vv_db - p1) / denom, 0.0, 1.0).astype(np.float64)

    # 2. Quantize to n_levels (16-32 levels)
    vv_quant = np.floor(vv_norm * (n_levels - 1)) / (n_levels - 1)

    # 3. Local variance on quantized image (window size = 5x5)
    mean    = uniform_filter(vv_quant,      size=window, mode="reflect")
    sq_mean = uniform_filter(vv_quant ** 2, size=window, mode="reflect")
    var     = np.maximum(sq_mean - mean ** 2, 0.0)

    # 4. Sanitize NaN/Inf
    contrast = np.nan_to_num(var, nan=0.0, posinf=0.0, neginf=0.0)
    return contrast.astype(np.float32)


def compute_features(vv_linear: np.ndarray, vh_linear: np.ndarray) -> dict:
    """
    Compute 5-channel feature dictionary:
      [vv_db, vh_db, ratio_db, ndpi, glcm_contrast]
    """
    vv_db = linear_to_db(vv_linear)
    vh_db = linear_to_db(vh_linear)

    ratio    = vv_vh_ratio_db(vv_db, vh_db)
    ndpi_idx = ndpi(vv_linear, vh_linear)
    contrast = glcm_contrast_approx(vv_db)

    return {
        "vv_db":         vv_db.astype(np.float32),
        "vh_db":         vh_db.astype(np.float32),
        "ratio_db":      ratio.astype(np.float32),
        "ndpi":          ndpi_idx.astype(np.float32),
        "glcm_contrast": contrast.astype(np.float32),
    }


def process_event(event: str, force: bool = True) -> None:
    npz_files = sorted(PREPROCESSED_DIR.glob(f"{event}_*.npz"))
    if not npz_files:
        print(f"[WARN] No preprocessed files for '{event}'. Run 02_preprocessing.py first.")
        return

    print(f"\n{'='*60}")
    print(f"  Feature engineering: {event}  ({len(npz_files)} chips)")
    print(f"{'='*60}")

    for idx, npz_path in enumerate(npz_files, 1):
        data = dict(np.load(npz_path, allow_pickle=False))

        if "vv_db" in data and not force:
            print(f"  [skip] features exist: {npz_path.name}")
            continue

        print(f"  [{idx:2d}/{len(npz_files)}] {npz_path.name} …", end=" ")

        vv_linear = data["vv"]
        vh_linear = data["vh"]

        feats = compute_features(vv_linear, vh_linear)
        data.update(feats)

        np.savez_compressed(npz_path, **data)
        print("done")

    print(f"  Features saved → {PREPROCESSED_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute derived SAR features")
    parser.add_argument(
        "--event",
        action="append",
        choices=[TRAIN_EVENT, CROSS_EVENT],
    )
    args = parser.parse_args()
    events = args.event or [TRAIN_EVENT, CROSS_EVENT]
    for ev in events:
        process_event(ev, force=True)


if __name__ == "__main__":
    main()
