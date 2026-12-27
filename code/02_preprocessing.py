#!/usr/bin/env python3
"""
02_preprocessing.py — SAR chip loading, calibration, domain correction, and speckle filtering.

Sen1Floods11 S1Hand GeoTIFFs store Sentinel-1 backscatter values in **dB** (decibels).
Values range typically from -50.0 dB to +5.0 dB.

Correct Preprocessing Steps:
  1. Load raw VV and VH bands in dB from GeoTIFF.
  2. Sanitize invalid/nodata values (e.g. values < -70 dB or NaN/Inf) by replacing with realistic background (-25 dB for VV, -30 dB for VH).
  3. Convert dB → Linear Power domain:  power = 10^(dB / 10).
     Speckle filtering MUST operate in linear power domain because SAR speckle obeys a multiplicative noise model.
  4. Apply custom Lee-Sigma speckle filter in the linear power domain.
  5. Compute Coefficient of Variation (CV) before and after filtering to verify speckle reduction.
  6. Save preprocessed linear and dB arrays to data/sen1floods11/preprocessed/{chip_id}.npz.

Usage:
    python code/02_preprocessing.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DATA_DIR, LABEL_DIR, SAR_DIR, SEED,
    SPECKLE_WINDOW, TRAIN_EVENT, CROSS_EVENT,
)
from filters.speckle_filter import (
    coefficient_of_variation,
    lee_sigma_filter,
    linear_to_db,
    db_to_linear,
)

np.random.seed(SEED)

PREPROCESSED_DIR = DATA_DIR / "preprocessed"
PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _validate_array(arr: np.ndarray, stage: str) -> None:
    """Print detailed summary of array values to verify health."""
    n_nan = int(np.sum(np.isnan(arr)))
    n_inf = int(np.sum(np.isinf(arr)))
    finite = arr[np.isfinite(arr)]
    vmin = float(finite.min()) if finite.size else float('nan')
    vmax = float(finite.max()) if finite.size else float('nan')
    vmean = float(finite.mean()) if finite.size else float('nan')
    vstd = float(finite.std()) if finite.size else float('nan')

    tag = "[INVALID ❗]" if (n_nan > 0 or n_inf > 0) else "[OK]"
    print(
        f"    {tag} {stage:32s} min={vmin:9.4f}  max={vmax:9.4f}  "
        f"mean={vmean:9.4f}  std={vstd:8.4f}  nan={n_nan}  inf={n_inf}"
    )


def load_sar_chip(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Load a Sen1Floods11 SAR GeoTIFF.

    Sen1Floods11 S1Hand chips store backscatter in decibels (dB).

    Returns
    -------
    vv_db     : (H, W) float32 in dB scale [-50, +10]
    vh_db     : (H, W) float32 in dB scale [-50, +10]
    vv_linear : (H, W) float32 in linear power scale [1e-5, 10.0]
    vh_linear : (H, W) float32 in linear power scale [1e-5, 10.0]
    profile   : rasterio profile
    """
    with rasterio.open(path) as src:
        profile = src.profile
        vv_raw = src.read(1).astype(np.float32)
        vh_raw = src.read(2).astype(np.float32)

    # Sanitize nodata / non-finite values in dB domain
    # Sen1Floods11 valid dB range is roughly -45 dB to +10 dB.
    vv_db = np.where(np.isfinite(vv_raw) & (vv_raw > -70.0) & (vv_raw < 30.0), vv_raw, -25.0).astype(np.float32)
    vh_db = np.where(np.isfinite(vh_raw) & (vh_raw > -70.0) & (vh_raw < 30.0), vh_raw, -30.0).astype(np.float32)

    # Convert dB -> linear power for speckle filtering
    vv_linear = np.maximum(db_to_linear(vv_db), 1e-6).astype(np.float32)
    vh_linear = np.maximum(db_to_linear(vh_db), 1e-6).astype(np.float32)

    return vv_db, vh_db, vv_linear, vh_linear, profile


def load_label_chip(path: Path) -> np.ndarray:
    """
    Load a Sen1Floods11 hand-label GeoTIFF.

    Returns
    -------
    label : (H, W) uint8 — 1 = water, 0 = non-water, 255 = invalid/nodata
    """
    with rasterio.open(path) as src:
        label = src.read(1)
    label = label.astype(np.uint8)
    return label


def _sample_roi(
    arr: np.ndarray,
    label: np.ndarray,
    water: bool,
    n: int = 64,
) -> np.ndarray:
    mask = (label == 1) if water else (label == 0)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return arr[:n, :n]
    cy = int(np.median(ys))
    cx = int(np.median(xs))
    half = n // 2
    r0, r1 = max(cy - half, 0), min(cy + half, arr.shape[0])
    c0, c1 = max(cx - half, 0), min(cx + half, arr.shape[1])
    return arr[r0:r1, c0:c1]


def cv_report(vv_raw_linear: np.ndarray, vv_filt_linear: np.ndarray, label: np.ndarray) -> dict:
    water_raw  = _sample_roi(vv_raw_linear,  label, water=True)
    water_filt = _sample_roi(vv_filt_linear, label, water=True)
    land_raw   = _sample_roi(vv_raw_linear,  label, water=False)
    land_filt  = _sample_roi(vv_filt_linear, label, water=False)

    return {
        "water_CV_before": coefficient_of_variation(water_raw),
        "water_CV_after":  coefficient_of_variation(water_filt),
        "land_CV_before":  coefficient_of_variation(land_raw),
        "land_CV_after":   coefficient_of_variation(land_filt),
    }


def process_event(event: str, force: bool = True) -> None:
    sar_files = sorted(SAR_DIR.glob(f"{event}_*_S1Hand.tif"))
    if not sar_files:
        print(f"[WARN] No SAR files found for event '{event}' in {SAR_DIR}.")
        return

    print(f"\n{'='*60}")
    print(f"  Preprocessing event: {event}  ({len(sar_files)} chips)")
    print(f"{'='*60}")

    all_cv_stats = []

    for idx, sar_path in enumerate(sar_files, 1):
        chip_id    = sar_path.stem
        label_name = chip_id.replace("S1Hand", "LabelHand") + ".tif"
        label_path = LABEL_DIR / label_name

        if not label_path.exists():
            print(f"  [skip] label not found: {label_path.name}")
            continue

        out_path = PREPROCESSED_DIR / f"{chip_id}.npz"
        if out_path.exists() and not force:
            print(f"  [skip] already preprocessed: {chip_id}")
            continue

        print(f"  [{idx:2d}/{len(sar_files)}] Processing {chip_id} …", end=" ")

        # 1. Load dB and convert to linear power
        vv_db_raw, vh_db_raw, vv_linear_raw, vh_linear_raw, _ = load_sar_chip(sar_path)
        label = load_label_chip(label_path)

        # 2. Speckle filter in linear power domain
        vv_result = lee_sigma_filter(vv_linear_raw, window=SPECKLE_WINDOW)
        vh_result = lee_sigma_filter(vh_linear_raw, window=SPECKLE_WINDOW)

        vv_filtered_linear = vv_result["filtered"]
        vh_filtered_linear = vh_result["filtered"]

        # 3. CV statistics in linear power domain
        cv = cv_report(vv_linear_raw, vv_filtered_linear, label)
        all_cv_stats.append({"chip": chip_id, **cv})

        # 4. Save preprocessed data
        np.savez_compressed(
            out_path,
            vv=vv_filtered_linear,               # filtered linear power
            vh=vh_filtered_linear,               # filtered linear power
            vv_raw=vv_linear_raw,                # raw linear power
            vh_raw=vh_linear_raw,
            vv_db_raw=vv_db_raw,                 # raw dB
            vh_db_raw=vh_db_raw,
            vv_local_mean=vv_result["local_mean"],
            vv_local_var=vv_result["local_var"],
            vv_noise_var=vv_result["noise_var"],
            vv_weight=vv_result["weight"],
            label=label,
        )
        print(f"done | water CV: {cv['water_CV_before']:.3f}→{cv['water_CV_after']:.3f}"
              f" | land CV: {cv['land_CV_before']:.3f}→{cv['land_CV_after']:.3f}")

    if all_cv_stats:
        wbf = np.mean([s["water_CV_before"] for s in all_cv_stats])
        waf = np.mean([s["water_CV_after"]  for s in all_cv_stats])
        lbf = np.mean([s["land_CV_before"]  for s in all_cv_stats])
        laf = np.mean([s["land_CV_after"]   for s in all_cv_stats])
        print(f"\n  CV summary ({event}):")
        print(f"    Water patch:  {wbf:.3f} → {waf:.3f}  ({'improved' if waf < wbf else 'degraded'})")
        print(f"    Land patch:   {lbf:.3f} → {laf:.3f}  (edge preservation: {'good' if laf >= lbf * 0.8 else 'over-smoothed'})")

    print(f"  Preprocessed files → {PREPROCESSED_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess SAR chips")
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
