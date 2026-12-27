"""
filters/speckle_filter.py — Speckle filters implemented from scratch.

Implements the Lee-Sigma filter (Lee, 1983; improved variant) working in
**linear power** domain, as required by the multiplicative noise model
underlying SAR speckle.

Key intermediate quantities are exposed so callers can inspect them:
  - local_mean
  - local_var
  - noise_var  (estimated from ENL)
  - weight     (adaptive Wiener-style weight)

Physical rationale
------------------
SAR speckle follows a multiplicative model:
    I = R * n
where R is the true reflectivity (signal) and n is the speckle noise
with unit mean and variance 1/L (L = number of looks).

The Lee filter minimises MSE by computing:
    I_filtered = mean + W * (I - mean)
where:
    W = local_signal_var / (local_signal_var + noise_var)
    local_signal_var = local_var - mean^2 / L      (multiplicative form)
    noise_var = mean^2 / L

This MUST be computed in linear power domain, not dB,
because the multiplicative model holds in linear power.
"""

import numpy as np
from scipy.ndimage import uniform_filter


# ── Helper ────────────────────────────────────────────────────────────────────

def _local_stats(img: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pixel-wise local mean and local variance using a square window.

    Parameters
    ----------
    img    : 2-D float array, linear power values
    window : integer kernel side length

    Returns
    -------
    mean   : same shape as img
    var    : same shape as img  (E[x^2] - E[x]^2, clamped to 0)
    """
    mean     = uniform_filter(img,      size=window, mode="reflect")
    sq_mean  = uniform_filter(img ** 2, size=window, mode="reflect")
    var      = sq_mean - mean ** 2
    var      = np.maximum(var, 0.0)   # numerical safety: variance is non-negative
    return mean, var


def estimate_enl(img: np.ndarray) -> float:
    """
    Estimate the Equivalent Number of Looks (ENL) from a homogeneous region.

    For SAR with multiplicative speckle, ENL ≈ (μ / σ)^2 over a
    spectrally homogeneous region.  We use the entire image as a
    rough estimate (acceptable for the noise variance denominator).

    Returns ENL (float, clamped to ≥ 1).
    """
    mu  = np.mean(img)
    sig = np.std(img)
    if sig < 1e-10 or mu < 1e-10:
        return 1.0
    enl = (mu / sig) ** 2
    return max(enl, 1.0)


# ── Lee-Sigma Filter ──────────────────────────────────────────────────────────

def lee_sigma_filter(
    sar_linear: np.ndarray,
    window: int = 7,
    enl: float | None = None,
) -> dict:
    """
    Refined Lee-Sigma speckle filter for single-look or multi-look SAR data.

    Works in **linear power** domain (NOT in dB).

    Parameters
    ----------
    sar_linear : 2-D float array
        Calibrated linear-power SAR intensity (σ⁰ or γ⁰).
        Must be > 0.
    window     : int
        Square filter window size in pixels (odd number recommended).
    enl        : float or None
        Known Equivalent Number of Looks.  If None, estimated from data.

    Returns
    -------
    dict with keys:
        "filtered"    – filtered image (linear power, same shape)
        "local_mean"  – pixel-wise local mean
        "local_var"   – pixel-wise local variance
        "noise_var"   – pixel-wise noise variance (mean^2 / ENL)
        "weight"      – pixel-wise adaptive weight W ∈ [0, 1]
    """
    img = sar_linear.astype(np.float64)

    # ── Step 1: Local statistics ──────────────────────────────────────────────
    local_mean, local_var = _local_stats(img, window)

    # ── Step 2: Noise variance from multiplicative model ─────────────────────
    # For multiplicative speckle:  noise_var = mean^2 / ENL
    # This is the variance of the speckle noise component at each pixel.
    if enl is None:
        enl = estimate_enl(img)

    noise_var = (local_mean ** 2) / enl          # pixel-wise noise variance
    noise_var = np.maximum(noise_var, 1e-10)      # avoid division by zero

    # ── Step 3: Signal variance (remove noise contribution from local var) ────
    # local_var = signal_var + noise_var  (in multiplicative regime)
    signal_var = np.maximum(local_var - noise_var, 0.0)

    # ── Step 4: Adaptive weight (Wiener filter coefficient) ──────────────────
    # W = signal_var / local_var
    #   = 0 → homogeneous region → fully replace with local mean (max smoothing)
    #   = 1 → heterogeneous edge → keep original value (no smoothing)
    denom  = np.maximum(local_var, 1e-10)
    weight = signal_var / denom
    weight = np.clip(weight, 0.0, 1.0)

    # ── Step 5: Filtered output ───────────────────────────────────────────────
    filtered = local_mean + weight * (img - local_mean)
    # Power cannot be negative, and must be strictly positive before log.
    # Use 1e-8 (not 0.0) so linear_to_db never receives exact zero.
    filtered = np.maximum(filtered, 1e-8)

    return {
        "filtered":   filtered.astype(np.float32),
        "local_mean": local_mean.astype(np.float32),
        "local_var":  local_var.astype(np.float32),
        "noise_var":  noise_var.astype(np.float32),
        "weight":     weight.astype(np.float32),
    }


# ── Frost Filter (bonus implementation) ──────────────────────────────────────

def frost_filter(
    sar_linear: np.ndarray,
    window: int = 7,
    damping: float = 2.0,
) -> np.ndarray:
    """
    Frost filter — exponential damping kernel adapted to local statistics.

    Parameters
    ----------
    sar_linear : 2-D linear power array
    window     : kernel size
    damping    : damping factor k (larger = more smoothing in homogeneous areas)

    Returns
    -------
    filtered array (linear power)
    """
    img  = sar_linear.astype(np.float64)
    half = window // 2
    rows, cols = img.shape
    out  = np.zeros_like(img)

    for r in range(rows):
        for c in range(cols):
            r0, r1 = max(r - half, 0), min(r + half + 1, rows)
            c0, c1 = max(c - half, 0), min(c + half + 1, cols)
            patch  = img[r0:r1, c0:c1]
            mu     = patch.mean()
            sig2   = patch.var()
            cv2    = sig2 / (mu ** 2 + 1e-10)   # local coefficient of variation^2

            # Build distance-weighted kernel
            pr, pc = np.meshgrid(
                np.arange(r0, r1) - r,
                np.arange(c0, c1) - c,
                indexing="ij",
            )
            dist   = np.sqrt(pr ** 2 + pc ** 2)
            kern   = np.exp(-damping * cv2 * dist)
            kern  /= kern.sum() + 1e-10
            out[r, c] = (kern * patch).sum()

    return out.astype(np.float32)


# ── Utility: dB conversions ───────────────────────────────────────────────────

def linear_to_db(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Convert linear power to dB.  Clamps near-zero values to eps before log.

    eps=1e-8 gives a floor of 10*log10(1e-8) = -80 dB, which is well below
    any physically meaningful SAR backscatter.  Using a smaller eps (e.g.
    1e-10) risks polluting statistics with -100 dB nodata sentinel values.
    """
    return 10.0 * np.log10(np.maximum(x, eps))


def db_to_linear(x_db: np.ndarray) -> np.ndarray:
    """Convert dB back to linear power."""
    return 10.0 ** (x_db / 10.0)


# ── Coefficient of Variation metric ──────────────────────────────────────────

def coefficient_of_variation(arr: np.ndarray) -> float:
    """CV = σ / μ  (dimensionless, computed in linear power domain)."""
    mu  = np.mean(arr)
    sig = np.std(arr)
    return float(sig / (mu + 1e-10))
