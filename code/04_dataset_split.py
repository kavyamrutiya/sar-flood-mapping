#!/usr/bin/env python3
"""
04_dataset_split.py — Fixed train / val / test split for Bolivia chips.

Split strategy (Chip ID Ordering)
────────────────────────────────────
Sen1Floods11 chips are 512×512 px tiles at 10 m resolution. We use a
**fixed split** along the sorted chip ID order:

  - Train      : 8 chips  (first ~53% of event)
  - Validation : 3 chips  (next ~20% of event — multi-chip statistical reliability)
  - Buffer     : 1 chip   (skipped between validation and test)
  - Test       : 3 chips  (last ~20% of event — held-out test)
  - Cross-Domain: 68 India chips

Outputs:
  data/sen1floods11/splits/
    train_chips.txt
    val_chips.txt
    test_chips.txt
    xdomain_chips.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, SEED, TRAIN_EVENT, CROSS_EVENT, read_chip_list

np.random.seed(SEED)

PREPROCESSED_DIR = DATA_DIR / "preprocessed"
SPLITS_DIR       = DATA_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def make_splits() -> None:
    bolivia_chips = sorted(PREPROCESSED_DIR.glob(f"{TRAIN_EVENT}_*.npz"))
    india_chips   = sorted(PREPROCESSED_DIR.glob(f"{CROSS_EVENT}_*.npz"))

    if not bolivia_chips:
        print(f"[WARN] No Bolivia chips found in {PREPROCESSED_DIR}.")
        print("       Run 01_download_data.py and 02_preprocessing.py first.")
        return

    n = len(bolivia_chips)

    if n == 15:
        # Standard 15-chip Bolivia event allocation: 8 train, 3 val, 1 buffer, 3 test
        n_test = 3
        n_buf  = 1
        n_val  = 3
        n_train = n - n_test - n_buf - n_val
    else:
        # Fallback ratio for arbitrary chip counts
        n_test  = max(1, int(n * 0.20))
        n_buf   = max(1, int(n * 0.07))
        n_val   = max(1, int(n * 0.20))
        n_train = n - n_test - n_buf - n_val

    train_chips = bolivia_chips[:n_train]
    val_chips   = bolivia_chips[n_train : n_train + n_val]
    # buffer chips skipped: bolivia_chips[n_train + n_val : n_train + n_val + n_buf]
    test_chips  = bolivia_chips[n_train + n_val + n_buf :]

    def _write(path: Path, chips: list) -> None:
        with open(path, "w") as f:
            for c in chips:
                f.write(c.name + "\n")
        print(f"  {path.name}: {len(chips)} chips")

    print(f"\n{'='*60}")
    print(f"  Dataset split — {TRAIN_EVENT} ({n} chips total)")
    print(f"{'='*60}")
    _write(SPLITS_DIR / "train_chips.txt",   train_chips)
    _write(SPLITS_DIR / "val_chips.txt",     val_chips)
    _write(SPLITS_DIR / "test_chips.txt",    test_chips)
    _write(SPLITS_DIR / "xdomain_chips.txt", india_chips)

    print(f"\n  Strategy: chip ID ordering split (deterministic)")
    print(f"    Train:  {len(train_chips)} chips")
    print(f"    Val:    {len(val_chips)} chips (statistically reliable multi-chip validation)")
    print(f"    Buffer: {n_buf} chip (skipped)")
    print(f"    Test:   {len(test_chips)} chips (held out)")
    print(f"    X-Dom:  {len(india_chips)} India chips")

    # Print breakdown of water/land for validation chips
    print(f"\n  Validation Chips Detail:")
    for vc in val_chips:
        data = np.load(vc)
        lbl = data["label"]
        w = int(np.sum(lbl == 1))
        l = int(np.sum(lbl == 0))
        nod = int(np.sum(lbl == 255))
        pct = (w / (w + l) * 100) if (w + l) > 0 else 0
        print(f"    - {vc.stem}: water={w:,} ({pct:.1f}%), land={l:,}, nodata={nod:,}")

    print(f"\n  Splits saved → {SPLITS_DIR}")


def load_split(split: str) -> list[Path]:
    p = SPLITS_DIR / f"{split}_chips.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run 04_dataset_split.py first.")
    return read_chip_list(p)


if __name__ == "__main__":
    make_splits()
