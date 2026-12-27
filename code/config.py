"""
config.py — Central configuration for the SAR flood mapping project.
All paths, seeds, and hyperparameters live here so every script
can import them without hard-coding values.
"""
import os
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ── Canonical Directory layout ───────────────────────────────────────────────
PROJECT_ROOT    = Path(__file__).parent.parent.resolve()
ROOT_DIR        = PROJECT_ROOT  # Alias for canonical naming

DATA_DIR        = PROJECT_ROOT / "data" / "sen1floods11"
RAW_DATA_DIR    = DATA_DIR      # Alias for canonical naming
SAR_DIR         = DATA_DIR / "S1Hand"
LABEL_DIR       = DATA_DIR / "LabelHand"
PREPROCESSED_DIR= DATA_DIR / "preprocessed"

CODE_DIR        = PROJECT_ROOT / "code"
CHECKPOINT_DIR  = PROJECT_ROOT / "checkpoint"
OUTPUT_DIR      = PROJECT_ROOT / "outputs"
FIGURES_DIR     = OUTPUT_DIR  / "figures"
METRICS_DIR     = OUTPUT_DIR  / "metrics"
PRED_DIR        = OUTPUT_DIR  / "predictions"
PROB_MAPS_DIR   = PRED_DIR    / "probability_maps"
OVERLAYS_DIR    = PRED_DIR    / "overlays"
EXPERIMENT_DIR  = OUTPUT_DIR  / "experiment"
LOGS_DIR        = OUTPUT_DIR  / "logs"

for _d in [CHECKPOINT_DIR, FIGURES_DIR, METRICS_DIR, PRED_DIR, PROB_MAPS_DIR, OVERLAYS_DIR, EXPERIMENT_DIR, LOGS_DIR, PREPROCESSED_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Sen1Floods11 — event / country codes ─────────────────────────────────────
TRAIN_EVENT   = "Bolivia"
CROSS_EVENT   = "India"

# ── Preprocessing ────────────────────────────────────────────────────────────
SPECKLE_WINDOW  = 7      # Lee-Sigma filter kernel size (pixels)
PATCH_SIZE      = 256    # crop size fed into the CNN
STRIDE          = 128    # stride for sliding-window patchification

# ── Dataset split ────────────────────────────────────────────────────────────
TRAIN_FRAC      = 0.70
VAL_FRAC        = 0.10

# ── Model ────────────────────────────────────────────────────────────────────
IN_CHANNELS     = 5      # VV, VH, VV/VH ratio, NDPI, GLCM contrast
NUM_CLASSES     = 1      # binary (water / non-water)
BASE_FILTERS    = 32     # first encoder block channel width

# ── Training ─────────────────────────────────────────────────────────────────
EPOCHS          = 50
BATCH_SIZE      = 8
LR              = 1e-3
WEIGHT_DECAY    = 1e-4
PATIENCE        = 10     # early-stopping patience (validation IoU)
DICE_WEIGHT     = 0.5    # combined loss = BCE * (1-w) + Dice * w

GCS_BASE = "https://storage.googleapis.com/sen1floods11"


def read_chip_list(path: Path) -> list[Path]:
    """Read a split file and locate each chip by filename in PREPROCESSED_DIR.

    Works wherever the project folder is stored, and fails if chips are missing
    rather than evaluating on an empty set.
    """
    names = [Path(line.strip()).name for line in Path(path).read_text().splitlines() if line.strip()]
    chips = [PREPROCESSED_DIR / name for name in names]
    missing = [c.name for c in chips if not c.exists()]
    if missing or not chips:
        raise FileNotFoundError(
            f"{len(missing)} of {len(chips)} chips in {path} not found in {PREPROCESSED_DIR}. "
            "Run steps 1 to 4 first."
        )
    return chips
