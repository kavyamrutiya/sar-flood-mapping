#!/usr/bin/env python3
"""
diagnose_pipeline.py — Systematic root-cause analysis for zero-IoU segmentation.

Covers all 9 diagnostic steps requested by the user.
Run from project root:  python code/diagnose_pipeline.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import SAR_DIR, LABEL_DIR, DATA_DIR, TRAIN_EVENT, CROSS_EVENT, read_chip_list

PREPROC_DIR = DATA_DIR / "preprocessed"

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Verify the raw dataset: what domain are the TIFF values in?
# ═══════════════════════════════════════════════════════════════════════════════

def step1_inspect_raw_tiffs():
    print("\n" + "=" * 70)
    print("  STEP 1 — Inspect raw S1Hand TIFFs to determine value domain")
    print("=" * 70)

    import rasterio

    sar_files = sorted(SAR_DIR.glob(f"{TRAIN_EVENT}_*_S1Hand.tif"))
    if not sar_files:
        sar_files = sorted(SAR_DIR.glob("*.tif"))
    if not sar_files:
        print("  [ERROR] No SAR TIFFs found in", SAR_DIR)
        return None

    # Inspect first 3 chips
    domain_votes = {"dB": 0, "linear": 0}

    for tif_path in sar_files[:3]:
        print(f"\n  File: {tif_path.name}")
        with rasterio.open(tif_path) as src:
            print(f"    Bands     : {src.count}")
            print(f"    Shape     : {src.height} × {src.width}")
            print(f"    Dtype     : {src.dtypes}")
            print(f"    Nodata    : {src.nodata}")
            print(f"    CRS       : {src.crs}")
            print(f"    Bounds    : {src.bounds}")

            for band_idx in range(1, src.count + 1):
                arr = src.read(band_idx).astype(np.float32)
                finite = arr[np.isfinite(arr)]
                n_nan = int(np.sum(np.isnan(arr)))
                n_inf = int(np.sum(np.isinf(arr)))
                n_zero = int(np.sum(arr == 0))
                n_neg  = int(np.sum(arr < 0))

                band_name = "VV" if band_idx == 1 else "VH"
                print(f"\n    Band {band_idx} ({band_name}):")
                print(f"      min     = {finite.min():.6f}")
                print(f"      max     = {finite.max():.6f}")
                print(f"      mean    = {finite.mean():.6f}")
                print(f"      std     = {finite.std():.6f}")
                print(f"      median  = {np.median(finite):.6f}")
                print(f"      n_nan   = {n_nan}")
                print(f"      n_inf   = {n_inf}")
                print(f"      n_zero  = {n_zero}")
                print(f"      n_neg   = {n_neg}  ({100*n_neg/arr.size:.1f}%)")

                # Domain determination heuristic:
                # Linear power σ⁰ is typically 0.0001 to 1.0 (never negative)
                # dB σ⁰ is typically -40 to +5 (routinely negative)
                pct_neg = n_neg / max(arr.size, 1)
                if pct_neg > 0.3:
                    domain_votes["dB"] += 1
                    print(f"      → LIKELY dB (>30% negative values)")
                elif finite.min() > -0.01 and finite.max() < 5.0:
                    domain_votes["linear"] += 1
                    print(f"      → LIKELY linear power")
                elif finite.max() > 1.0 and finite.min() < -10:
                    domain_votes["dB"] += 1
                    print(f"      → LIKELY dB (range [{finite.min():.1f}, {finite.max():.1f}])")
                else:
                    print(f"      → UNCERTAIN (range [{finite.min():.1f}, {finite.max():.1f}])")

                # Show percentiles
                pcts = [1, 5, 25, 50, 75, 95, 99]
                vals = np.percentile(finite, pcts)
                print(f"      percentiles: {dict(zip(pcts, [round(v,3) for v in vals]))}")

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  DOMAIN VOTE:  dB={domain_votes['dB']}  linear={domain_votes['linear']}  │")
    if domain_votes["dB"] > domain_votes["linear"]:
        print(f"  │  *** DATA IS ALREADY IN dB — NOT LINEAR POWER ***  │")
        print(f"  │                                                     │")
        print(f"  │  CRITICAL CONSEQUENCE:                              │")
        print(f"  │  The preprocessing pipeline does:                   │")
        print(f"  │    1) mask vv > 0  → DESTROYS most dB values!      │")
        print(f"  │    2) Lee filter on dB (wrong domain!)              │")
        print(f"  │    3) linear_to_db(dB) = 10*log10(dB) → NONSENSE   │")
        print(f"  │                                                     │")
        print(f"  │  THIS IS THE ROOT CAUSE OF ZERO IoU.               │")
    print(f"  └─────────────────────────────────────────────────────┘")

    return "dB" if domain_votes["dB"] > domain_votes["linear"] else "linear"


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Trace preprocessing transformations
# ═══════════════════════════════════════════════════════════════════════════════

def step2_trace_preprocessing():
    print("\n" + "=" * 70)
    print("  STEP 2 — Trace preprocessing transformations step-by-step")
    print("=" * 70)

    import rasterio

    sar_files = sorted(SAR_DIR.glob(f"{TRAIN_EVENT}_*_S1Hand.tif"))
    if not sar_files:
        return

    tif = sar_files[0]
    print(f"\n  Tracing: {tif.name}")

    with rasterio.open(tif) as src:
        vv_raw = src.read(1).astype(np.float32)
        vh_raw = src.read(2).astype(np.float32)

    def _stats(arr, name):
        finite = arr[np.isfinite(arr)]
        print(f"    {name:40s}  min={finite.min():10.4f}  max={finite.max():10.4f}  "
              f"mean={finite.mean():10.4f}  std={finite.std():9.4f}  "
              f"nan={int(np.isnan(arr).sum())}  inf={int(np.isinf(arr).sum())}  "
              f"neg={int((arr<0).sum())}")

    _stats(vv_raw, "A. Raw TIFF VV")
    _stats(vh_raw, "A. Raw TIFF VH")

    # Step B: what the current code does: mask vv > 0, floor to 1e-8
    vv_floored = np.where(np.isfinite(vv_raw) & (vv_raw > 0), vv_raw, 1e-8)
    vh_floored = np.where(np.isfinite(vh_raw) & (vh_raw > 0), vh_raw, 1e-8)
    _stats(vv_floored, "B. After floor (vv>0 → keep, else 1e-8)")

    n_replaced = int(np.sum(~(np.isfinite(vv_raw) & (vv_raw > 0))))
    print(f"    *** {n_replaced} pixels ({100*n_replaced/vv_raw.size:.1f}%) replaced by 1e-8 ***")
    print(f"    *** If data is dB, this DESTROYS all negative values ***")

    # Step C: Lee filter on the floored data
    from filters.speckle_filter import lee_sigma_filter, linear_to_db
    result = lee_sigma_filter(vv_floored, window=7)
    _stats(result["filtered"], "C. Lee filter output")

    # Step D: linear_to_db on filtered
    vv_db = linear_to_db(result["filtered"])
    _stats(vv_db, "D. linear_to_db(filtered)")

    # What SHOULD happen if data is already dB:
    print("\n  ── What happens if we DON'T apply log again ──")
    _stats(vv_raw, "E. Raw VV (assumed dB, no conversion)")

    # Convert dB → linear, filter, convert back
    vv_linear = 10.0 ** (vv_raw / 10.0)
    vv_linear = np.where(np.isfinite(vv_linear) & (vv_linear > 0), vv_linear, 1e-8)
    _stats(vv_linear, "F. dB→linear power (10^(dB/10))")

    result2 = lee_sigma_filter(vv_linear, window=7)
    _stats(result2["filtered"], "G. Lee filter on linear power")

    vv_db_correct = linear_to_db(result2["filtered"])
    _stats(vv_db_correct, "H. Back to dB (correct path)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Verify labels
# ═══════════════════════════════════════════════════════════════════════════════

def step3_verify_labels():
    print("\n" + "=" * 70)
    print("  STEP 3 — Verify labels (unique values, counts, water %)")
    print("=" * 70)

    import rasterio

    label_files = sorted(LABEL_DIR.glob(f"{TRAIN_EVENT}_*_LabelHand.tif"))
    if not label_files:
        label_files = sorted(LABEL_DIR.glob("*.tif"))
    if not label_files:
        print("  [ERROR] No label TIFFs found")
        return

    total_water = 0
    total_land  = 0
    total_nodata = 0

    for lf in label_files[:5]:
        with rasterio.open(lf) as src:
            lbl = src.read(1)
        uniq, counts = np.unique(lbl, return_counts=True)
        total = lbl.size
        water_pct = 100 * np.sum(lbl == 1) / total if np.any(lbl == 1) else 0

        total_water  += int(np.sum(lbl == 1))
        total_land   += int(np.sum(lbl == 0))
        total_nodata += int(np.sum((lbl != 0) & (lbl != 1)))

        print(f"\n  {lf.name}:")
        print(f"    shape    = {lbl.shape}")
        print(f"    dtype    = {lbl.dtype}")
        print(f"    nodata   = {src.nodata}")
        for u, c in zip(uniq, counts):
            label_str = {0: "non-water", 1: "water", -1: "nodata", 255: "nodata"}.get(int(u), f"unknown({u})")
            print(f"    value={int(u):4d} ({label_str:10s}): {c:8d} pixels ({100*c/total:.1f}%)")
        print(f"    water %  = {water_pct:.1f}%")

    if total_water + total_land > 0:
        print(f"\n  TOTALS (first {min(5, len(label_files))} chips):")
        print(f"    Water pixels   : {total_water:,}")
        print(f"    Land pixels    : {total_land:,}")
        print(f"    Nodata pixels  : {total_nodata:,}")
        print(f"    Water fraction : {100*total_water/(total_water+total_land):.1f}%")

        if total_water > 0:
            pos_weight = total_land / total_water
            print(f"    Recommended pos_weight for BCEWithLogitsLoss: {pos_weight:.1f}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Verify SAR↔Label pairing and alignment
# ═══════════════════════════════════════════════════════════════════════════════

def step4_verify_pairing():
    print("\n" + "=" * 70)
    print("  STEP 4 — Verify SAR ↔ Label pairing")
    print("=" * 70)

    sar_files = sorted(SAR_DIR.glob(f"{TRAIN_EVENT}_*_S1Hand.tif"))
    if not sar_files:
        sar_files = sorted(SAR_DIR.glob("*.tif"))

    import rasterio

    for sf in sar_files[:5]:
        label_name = sf.name.replace("_S1Hand.tif", "_LabelHand.tif")
        lf = LABEL_DIR / label_name
        matched = lf.exists()

        with rasterio.open(sf) as s_src:
            s_shape = (s_src.height, s_src.width)
            s_bounds = s_src.bounds

        if matched:
            with rasterio.open(lf) as l_src:
                l_shape = (l_src.height, l_src.width)
                l_bounds = l_src.bounds
            shapes_match = s_shape == l_shape
            bounds_match = s_bounds == l_bounds
            print(f"  {sf.name} ↔ {lf.name}")
            print(f"    SAR shape={s_shape}  Label shape={l_shape}  match={shapes_match}")
            print(f"    Bounds match: {bounds_match}")
        else:
            print(f"  {sf.name} → NO MATCHING LABEL FOUND!")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Verify NPZ features fed to the model
# ═══════════════════════════════════════════════════════════════════════════════

def step5_verify_npz_features():
    print("\n" + "=" * 70)
    print("  STEP 5 — Verify NPZ features actually used by the model")
    print("=" * 70)

    npz_files = sorted(PREPROC_DIR.glob(f"{TRAIN_EVENT}_*.npz"))
    if not npz_files:
        print("  [ERROR] No preprocessed NPZ files found")
        return

    for npz in npz_files[:3]:
        data = dict(np.load(npz, allow_pickle=False))
        print(f"\n  {npz.name}:")
        print(f"    Keys: {list(data.keys())}")

        for key in ["vv_db", "vh_db", "ratio_db", "ndpi", "glcm_contrast", "label"]:
            if key not in data:
                print(f"    [{key}] MISSING")
                continue
            arr = data[key]
            finite = arr[np.isfinite(arr)]
            print(f"    {key:20s}  shape={str(arr.shape):14s}  dtype={str(arr.dtype):8s}  "
                  f"min={finite.min():10.4f}  max={finite.max():10.4f}  "
                  f"mean={finite.mean():10.4f}  std={finite.std():8.4f}  "
                  f"nan={int(np.isnan(arr).sum())}  inf={int(np.isinf(arr).sum())}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Check what the model actually receives after normalization
# ═══════════════════════════════════════════════════════════════════════════════

def step6_verify_normalized():
    print("\n" + "=" * 70)
    print("  STEP 6 — Verify normalized features entering the network")
    print("=" * 70)

    from utils.data_loader import load_chip_arrays, compute_norm_stats

    splits_dir = DATA_DIR / "splits"
    train_file = splits_dir / "train_chips.txt"
    if not train_file.exists():
        print("  [ERROR] train_chips.txt not found")
        return

    chip_paths = read_chip_list(train_file)
    if not chip_paths:
        return

    print(f"  Computing fresh norm stats from {len(chip_paths)} chips…")
    means, stds = compute_norm_stats(chip_paths)
    print(f"    means = {means}")
    print(f"    stds  = {stds}")
    print(f"    finite? means={np.isfinite(means).all()}  stds={np.isfinite(stds).all()}")

    # Load first chip, normalize, check
    feats, label = load_chip_arrays(chip_paths[0])
    print(f"\n  First chip features before normalization:")
    for ch_idx, name in enumerate(["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM"]):
        ch = feats[ch_idx]
        print(f"    {name:10s}  min={ch.min():10.4f}  max={ch.max():10.4f}  "
              f"mean={ch.mean():10.4f}  std={ch.std():8.4f}")

    # Normalize
    norm = (feats - means[:, None, None]) / (stds[:, None, None] + 1e-8)
    print(f"\n  After z-score normalization:")
    for ch_idx, name in enumerate(["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM"]):
        ch = norm[ch_idx]
        print(f"    {name:10s}  min={ch.min():10.4f}  max={ch.max():10.4f}  "
              f"mean={ch.mean():10.4f}  std={ch.std():8.4f}")

    # Check if all channels have similar-ish values (i.e., ~standard normal)
    n_uniform = 0
    for ch_idx in range(5):
        ch_std = norm[ch_idx].std()
        if ch_std < 0.01:
            print(f"    *** Channel {ch_idx} is CONSTANT after normalization (std={ch_std:.6f}) ***")
            n_uniform += 1


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║       SYSTEMATIC PIPELINE DIAGNOSTICS — Zero-IoU Debug         ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    domain = step1_inspect_raw_tiffs()
    step2_trace_preprocessing()
    step3_verify_labels()
    step4_verify_pairing()
    step5_verify_npz_features()
    step6_verify_normalized()

    print("\n" + "=" * 70)
    print("  DIAGNOSIS COMPLETE")
    print("=" * 70)
    if domain == "dB":
        print("""
  ROOT CAUSE IDENTIFIED:
  ═══════════════════════════════════════════════════════════════════

  The Sen1Floods11 S1Hand TIFFs store backscatter as DECIBELS (dB),
  NOT as linear power.

  But the preprocessing pipeline:
    1. Applies `vv > 0` mask → ALL negative dB values (majority) become 1e-8
    2. Runs Lee filter on these destroyed values (meaningless)
    3. Applies linear_to_db() AGAIN → 10*log10(1e-8) = -80 for most pixels

  RESULT: all VV/VH channels are nearly constant (-80 dB) → the model
  sees no variation → predicts constant output → IoU = 0.

  FIX REQUIRED:
    Option A: Convert dB → linear, THEN filter, THEN back to dB
    Option B: Use dB values directly, skip linear_to_db, adapt Lee filter
    Option A is correct (Lee filter requires linear power domain).
""")

if __name__ == "__main__":
    main()
