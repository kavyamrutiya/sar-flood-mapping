"""
utils/data_loader.py — PyTorch Dataset and DataLoader for SAR chips.

Each chip is a 512×512 px scene; we patchify it into (PATCH_SIZE × PATCH_SIZE)
crops with a sliding window so the network sees many sub-scenes per chip.
During training, random crops + augmentations are used.
During evaluation, non-overlapping crops cover the full chip.
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PATCH_SIZE, SEED, STRIDE


# ── Channel normalization statistics (computed from training set mean) ────────
# Values are approximate global stats from Sen1Floods11 Bolivia event.
# A proper implementation would compute these from the actual training chips
# during 04_dataset_split.py and save them; here we use reasonable defaults
# that are updated by the training script if compute_norm_stats is called.

CHANNEL_NAMES = ["VV_dB", "VH_dB", "ratio_dB", "NDPI", "GLCM_contrast"]
CHANNEL_MEANS = np.array([-14.5, -20.3,   5.8,  0.28, 0.12], dtype=np.float32)
CHANNEL_STDS  = np.array([  4.2,   4.5,   3.1,  0.18, 0.09], dtype=np.float32)


def load_chip_arrays(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the 5-channel feature stack and binary label from an NPZ file.

    Returns
    -------
    features : (5, H, W) float32  — guaranteed finite (NaN/Inf replaced by 0)
    label    : (H, W) uint8 — 0=non-water, 1=water, 255=ignore
    """
    data = np.load(npz_path, allow_pickle=False)
    required = ["vv_db", "vh_db", "ratio_db", "ndpi", "glcm_contrast", "label"]
    for key in required:
        if key not in data:
            raise KeyError(
                f"Key '{key}' missing from {npz_path.name}. "
                "Run 02_preprocessing.py and 03_feature_engineering.py first."
            )
    features = np.stack(
        [data["vv_db"], data["vh_db"], data["ratio_db"],
         data["ndpi"], data["glcm_contrast"]],
        axis=0,
    ).astype(np.float32)                             # (5, H, W)
    label = data["label"].astype(np.uint8)            # (H, W)

    # ── Sanitize: replace any NaN / ±Inf with 0.0 ──────────────────────────
    # NaN or Inf at this stage would propagate through normalization and
    # produce NaN losses.  Clamp to 0 and rely on the 255-label mask in the
    # loss to ignore truly invalid pixels.
    if not np.isfinite(features).all():
        n_bad = int(np.sum(~np.isfinite(features)))
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"  [WARN] {npz_path.name}: replaced {n_bad} non-finite feature values with 0")

    return features, label


def normalize(features: np.ndarray,
              means: np.ndarray = CHANNEL_MEANS,
              stds:  np.ndarray = CHANNEL_STDS) -> np.ndarray:
    """Per-channel z-score normalization."""
    means = means[:, None, None]   # (5, 1, 1)
    stds  = stds[:, None, None]
    return (features - means) / (stds + 1e-8)


class SARPatchDataset(Dataset):
    """
    Dataset that serves PATCH_SIZE × PATCH_SIZE crops from a list of chips.

    Training mode : random crop + random horizontal/vertical flip
    Eval mode     : sliding-window non-overlapping crops
    """

    def __init__(
        self,
        chip_paths: list[Path],
        patch_size: int = PATCH_SIZE,
        stride: int = STRIDE,
        augment: bool = True,
        means: np.ndarray = CHANNEL_MEANS,
        stds: np.ndarray  = CHANNEL_STDS,
        seed: int = SEED,
    ):
        self.patch_size = patch_size
        self.stride     = stride
        self.augment    = augment
        self.means      = means
        self.stds       = stds
        self._rng       = random.Random(seed)

        # Pre-load all chips into memory (512×512 float32 × 5 ch ≈ 5 MB/chip)
        self.chips: list[tuple[np.ndarray, np.ndarray]] = []
        for p in chip_paths:
            try:
                feats, label = load_chip_arrays(p)
                self.chips.append((feats, label))
            except Exception as exc:
                print(f"  [WARN] Skipping {p.name}: {exc}")

        # Pre-compute all (chip_idx, row, col) patch indices for eval mode
        self._patch_index: list[tuple[int, int, int]] = []
        for ci, (feats, _) in enumerate(self.chips):
            _, H, W = feats.shape
            for r in range(0, H - patch_size + 1, stride):
                for c in range(0, W - patch_size + 1, stride):
                    self._patch_index.append((ci, r, c))

    def __len__(self) -> int:
        if self.augment:
            # In training mode, return a fixed number of random crops per epoch
            return max(len(self._patch_index), 200)
        return len(self._patch_index)

    def _random_crop(self, features: np.ndarray, label: np.ndarray):
        _, H, W = features.shape
        ps = self.patch_size
        r = self._rng.randint(0, H - ps)
        c = self._rng.randint(0, W - ps)
        return features[:, r:r+ps, c:c+ps], label[r:r+ps, c:c+ps]

    def _augment(self, features: np.ndarray, label: np.ndarray):
        # Random horizontal flip
        if self._rng.random() > 0.5:
            features = features[:, :, ::-1].copy()
            label    = label[:, ::-1].copy()
        # Random vertical flip
        if self._rng.random() > 0.5:
            features = features[:, ::-1, :].copy()
            label    = label[::-1, :].copy()
        return features, label

    def __getitem__(self, idx: int):
        if self.augment:
            # Random chip weighted by chip size
            ci = self._rng.randint(0, len(self.chips) - 1)
            feats, label = self.chips[ci]
            feats, label = self._random_crop(feats, label)
            feats, label = self._augment(feats, label)
        else:
            ci, r, c = self._patch_index[idx]
            feats, label = self.chips[ci]
            ps = self.patch_size
            feats = feats[:, r:r+ps, c:c+ps]
            label = label[r:r+ps, c:c+ps]

        feats = normalize(feats, self.means, self.stds)

        # Convert label: keep 0 and 1, set 255 → ignore token handled in loss
        label_t = torch.from_numpy(label.copy()).long()
        feats_t = torch.from_numpy(feats.copy())
        return feats_t, label_t


def make_dataloader(
    chip_paths: list[Path],
    batch_size: int,
    augment: bool,
    num_workers: int = 0,
    means: np.ndarray = CHANNEL_MEANS,
    stds: np.ndarray  = CHANNEL_STDS,
) -> DataLoader:
    dataset = SARPatchDataset(
        chip_paths=chip_paths,
        augment=augment,
        means=means,
        stds=stds,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=augment,
    )


def compute_norm_stats(chip_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-channel mean and std from a list of chips (training set only).

    Returns (means, stds) arrays of shape (5,).

    BUG FIXED (was: count incremented once per channel × 5 channels, giving
    5× too many counts per chip; after chip 2+ the //5 correction failed and
    count diverged → (sums/count)² > sq_sum/count → negative variance → NaN stds).
    FIX: count is incremented exactly once per chip (number of valid pixels).
    Variance is clamped ≥ 0 before sqrt.  Std is floored at 1.0 to avoid
    divide-by-zero in channels that are near-constant.
    """
    sums   = np.zeros(5, dtype=np.float64)
    sq_sum = np.zeros(5, dtype=np.float64)
    count  = 0                                       # total valid pixels (once per chip)

    for p in chip_paths:
        try:
            feats, label = load_chip_arrays(p)
        except Exception as exc:
            print(f"  [WARN] Skipping {p.name} in norm stats: {exc}")
            continue

        valid_mask = label != 255                    # (H, W) boolean
        n_valid    = int(valid_mask.sum())
        if n_valid == 0:
            continue

        # Accumulate once per chip — NOT once per channel
        count += n_valid
        for ch in range(5):
            ch_vals     = feats[ch][valid_mask].astype(np.float64)
            sums[ch]   += ch_vals.sum()
            sq_sum[ch] += (ch_vals ** 2).sum()

    if count == 0:
        print("  [WARN] No valid pixels found — falling back to hardcoded defaults.")
        return CHANNEL_MEANS.copy(), CHANNEL_STDS.copy()

    means = (sums / count).astype(np.float32)

    # Variance = E[x²] - E[x]²  — clamp to ≥ 0 before sqrt
    # (numerical errors can make it slightly negative for near-constant channels)
    variance = np.maximum(sq_sum / count - (sums / count) ** 2, 0.0)
    stds     = np.sqrt(variance).astype(np.float32)

    # Replace near-zero std with 1.0 to avoid divide-by-zero in normalization
    stds = np.where(stds < 1e-6, 1.0, stds)

    return means, stds
