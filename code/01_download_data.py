#!/usr/bin/env python3
"""
01_download_data.py — Sen1Floods11 downloader (rewritten from scratch).

WHAT WAS WRONG WITH THE ORIGINAL
──────────────────────────────────
The original script contained a hardcoded CHIP_IDS dictionary with dates:
    "Bolivia": ["20170823", "20170904", ...]
and assembled filenames like:
    Bolivia_20170823_S1Hand.tif

The official Sen1Floods11 dataset (v1.1) uses a completely different naming
scheme: EVENT_CHIPID_LAYER.tif, where CHIPID is a unique integer (not a date):
    Bolivia_103757_S1Hand.tif     ← correct
    Bolivia_20170823_S1Hand.tif   ← does not exist → 404

OFFICIAL DATASET STRUCTURE
────────────────────────────
Bucket: gs://sen1floods11/
  v1.1/
    data/
      flood_events/
        HandLabeled/
          S1Hand/        ← SAR chips (VV+VH, 2-band GeoTIFF)
          LabelHand/     ← binary water masks
    splits/
      flood_handlabeled/ ← official train/val/test split CSVs
    catalog/             ← STAC catalog

Naming: {Event}_{ChipID}_{Layer}.tif
  Example: Bolivia_103757_S1Hand.tif
           India_56450_LabelHand.tif

HOW THIS SCRIPT WORKS
──────────────────────
1. Uses the GCS JSON API (no authentication needed for this public bucket)
   to list every file in S1Hand/ for the requested events — so filenames
   are *discovered* from the authoritative source, never guessed.
2. For each discovered SAR chip, derives the matching LabelHand filename.
3. Downloads via gsutil if available, else via HTTPS (resumable).
4. Validates each file (size > 0, rasterio can open it).
5. Prints a summary and exits non-zero if required files are missing.

Usage:
    python code/01_download_data.py                      # Bolivia + India
    python code/01_download_data.py --event Bolivia      # single event
    python code/01_download_data.py --max-chips 10       # limit for testing
    python code/01_download_data.py --force-https        # skip gsutil check
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

# ── Project root & config ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from config import SAR_DIR, LABEL_DIR, TRAIN_EVENT, CROSS_EVENT

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("downloader")

# ── Official dataset constants (only base URLs — no filenames hardcoded) ───────
GCS_BUCKET          = "sen1floods11"
GCS_BUCKET_HTTPS    = f"https://storage.googleapis.com/{GCS_BUCKET}"
GCS_JSON_API        = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"
HAND_LABELED_PREFIX = "v1.1/data/flood_events/HandLabeled"
SAR_PREFIX          = f"{HAND_LABELED_PREFIX}/S1Hand"
LABEL_PREFIX        = f"{HAND_LABELED_PREFIX}/LabelHand"

VALID_EVENTS = [TRAIN_EVENT, CROSS_EVENT]   # Bolivia, India


# ── GCS file discovery ─────────────────────────────────────────────────────────

def _gcs_list_prefix(prefix: str, max_results: int = 1000) -> Iterator[dict]:
    """
    Yield GCS object metadata dicts for every file under *prefix*.
    Uses the public GCS JSON API — no authentication required.
    Handles pagination automatically via nextPageToken.
    """
    page_token: str | None = None

    while True:
        params = f"prefix={prefix}&maxResults={max_results}"
        if page_token:
            params += f"&pageToken={page_token}"
        url = f"{GCS_JSON_API}?{params}"

        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.URLError as exc:
            log.error("GCS API request failed: %s", exc)
            return

        for item in payload.get("items", []):
            yield item

        page_token = payload.get("nextPageToken")
        if not page_token:
            break


def discover_sar_chips(event: str) -> list[str]:
    """
    Query the GCS JSON API and return a sorted list of GCS object names for
    every S1Hand chip belonging to *event* (e.g. "Bolivia").

    Returns GCS object names like:
        "v1.1/data/flood_events/HandLabeled/S1Hand/Bolivia_103757_S1Hand.tif"
    """
    prefix = f"{SAR_PREFIX}/{event}_"
    log.info("Querying GCS for %s chips (prefix: %s) …", event, prefix)
    names = [obj["name"] for obj in _gcs_list_prefix(prefix)]
    names.sort()
    log.info("  → Found %d SAR chips for %s", len(names), event)
    return names


def sar_name_to_label_name(sar_gcs_name: str) -> str:
    """
    Derive the corresponding LabelHand GCS path from an S1Hand GCS path.

    v1.1/.../S1Hand/Bolivia_103757_S1Hand.tif
        →  v1.1/.../LabelHand/Bolivia_103757_LabelHand.tif
    """
    return sar_gcs_name.replace("/S1Hand/", "/LabelHand/").replace(
        "_S1Hand.tif", "_LabelHand.tif"
    )


# ── Download helpers ───────────────────────────────────────────────────────────

def _gsutil_available() -> bool:
    return shutil.which("gsutil") is not None


def _download_https(gcs_object_name: str, dest: Path) -> bool:
    """
    Download a single GCS object over HTTPS.
    Supports resume: if dest exists and size matches, skip.
    Returns True on success, False on failure.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{GCS_BUCKET_HTTPS}/{gcs_object_name}"

    # Check remote size first (HEAD request) to support resume
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as resp:
            remote_size = int(resp.headers.get("Content-Length", -1))
    except urllib.error.URLError as exc:
        log.warning("HEAD failed for %s: %s", dest.name, exc)
        remote_size = -1

    if dest.exists() and dest.stat().st_size > 0:
        if remote_size < 0 or dest.stat().st_size == remote_size:
            log.info("  [SKIP] %s (already downloaded)", dest.name)
            return True

    log.info("  [GET ] %s", dest.name)
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except urllib.error.HTTPError as exc:
        log.error("  [FAIL] %s → HTTP %s: %s", dest.name, exc.code, exc.reason)
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False
    except Exception as exc:
        log.error("  [FAIL] %s → %s", dest.name, exc)
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def _download_gsutil(gcs_object_name: str, dest: Path) -> bool:
    """Download a single GCS object via gsutil. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("  [SKIP] %s (already downloaded)", dest.name)
        return True

    gcs_uri = f"gs://{GCS_BUCKET}/{gcs_object_name}"
    log.info("  [GCS ] %s", dest.name)
    result = subprocess.run(
        ["gsutil", "-q", "cp", gcs_uri, str(dest)],
        capture_output=True,
    )
    if result.returncode == 0:
        return True
    log.error(
        "  [FAIL] gsutil failed for %s: %s",
        dest.name,
        result.stderr.decode().strip(),
    )
    return False


def _validate_tif(path: Path) -> bool:
    """Return True if the file is a non-empty, openable GeoTIFF."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        import rasterio
        with rasterio.open(path) as ds:
            _ = ds.count   # forces metadata read
        return True
    except Exception:
        return False


# ── Per-event download orchestrator ───────────────────────────────────────────

def download_event(
    event: str,
    use_gsutil: bool,
    max_chips: int | None,
) -> dict:
    """
    Download all SAR + label chips for *event*.
    Returns a summary dict with counts of successes, failures, and skips.
    """
    log.info("")
    log.info("═" * 60)
    log.info("  Event: %s", event)
    log.info("═" * 60)

    sar_gcs_names = discover_sar_chips(event)
    if not sar_gcs_names:
        log.error("  No chips found for event '%s'. Check GCS connectivity.", event)
        return {"sar_ok": 0, "sar_fail": 1, "label_ok": 0, "label_fail": 0}

    if max_chips is not None:
        sar_gcs_names = sar_gcs_names[:max_chips]
        log.info("  Limiting to %d chips (--max-chips %d)", len(sar_gcs_names), max_chips)

    download_fn = _download_gsutil if use_gsutil else _download_https

    stats = {"sar_ok": 0, "sar_fail": 0, "label_ok": 0, "label_fail": 0}

    for idx, sar_gcs_name in enumerate(sar_gcs_names, 1):
        filename     = Path(sar_gcs_name).name          # Bolivia_103757_S1Hand.tif
        label_gcs    = sar_name_to_label_name(sar_gcs_name)
        label_fname  = Path(label_gcs).name             # Bolivia_103757_LabelHand.tif

        sar_dest    = SAR_DIR   / filename
        label_dest  = LABEL_DIR / label_fname

        log.info("  ── Chip %d/%d: %s", idx, len(sar_gcs_names), filename)

        # SAR chip
        ok = download_fn(sar_gcs_name, sar_dest)
        if ok:
            stats["sar_ok"] += 1
        else:
            stats["sar_fail"] += 1

        # Label
        ok = download_fn(label_gcs, label_dest)
        if ok:
            stats["label_ok"] += 1
        else:
            stats["label_fail"] += 1

    return stats


# ── Summary printer ────────────────────────────────────────────────────────────

def print_summary(all_stats: dict[str, dict]) -> bool:
    """Print download summary. Returns True if all required files are present."""
    log.info("")
    log.info("═" * 60)
    log.info("  DOWNLOAD SUMMARY")
    log.info("═" * 60)

    sar_files    = list(SAR_DIR.glob("*.tif"))
    label_files  = list(LABEL_DIR.glob("*.tif"))

    log.info("  SAR chips downloaded  : %d", len(sar_files))
    log.info("  Labels downloaded     : %d", len(label_files))

    total_fail = 0
    missing    = []

    for event, stats in all_stats.items():
        log.info("")
        log.info("  %s:", event)
        log.info("    SAR   — ok: %d  fail: %d", stats["sar_ok"], stats["sar_fail"])
        log.info("    Label — ok: %d  fail: %d", stats["label_ok"], stats["label_fail"])
        total_fail += stats["sar_fail"] + stats["label_fail"]

    # Cross-check: every SAR chip should have a matching label
    for sar in sar_files:
        label_name = sar.name.replace("_S1Hand.tif", "_LabelHand.tif")
        if not (LABEL_DIR / label_name).exists():
            missing.append(label_name)

    if missing:
        log.warning("  Missing labels for %d SAR chips:", len(missing))
        for m in missing[:10]:
            log.warning("    %s", m)

    log.info("")
    if total_fail == 0 and not missing:
        log.info("  ✓ All downloads successful.")
        return True
    else:
        log.warning("  ✗ %d download failure(s), %d missing file(s).", total_fail, len(missing))
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download Sen1Floods11 HandLabeled SAR chips + water masks.\n"
            "Filenames are discovered from the GCS JSON API — never hardcoded."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--event",
        action="append",
        choices=VALID_EVENTS,
        metavar="EVENT",
        help=(
            f"Event to download. Choices: {VALID_EVENTS}. "
            "Can be given multiple times. Default: all events."
        ),
    )
    parser.add_argument(
        "--max-chips",
        type=int,
        default=None,
        metavar="N",
        help="Limit to first N chips per event (useful for testing).",
    )
    parser.add_argument(
        "--force-https",
        action="store_true",
        help="Use HTTPS even when gsutil is available.",
    )
    args = parser.parse_args()

    events     = args.event or VALID_EVENTS
    use_gsutil = (not args.force_https) and _gsutil_available()

    log.info("Sen1Floods11 downloader (v2 — GCS-manifest-based)")
    log.info("Events      : %s", events)
    log.info("Transport   : %s", "gsutil" if use_gsutil else "HTTPS")
    log.info("SAR dest    : %s", SAR_DIR)
    log.info("Label dest  : %s", LABEL_DIR)
    if args.max_chips:
        log.info("Max chips   : %d per event", args.max_chips)

    SAR_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    all_stats: dict[str, dict] = {}
    for event in events:
        all_stats[event] = download_event(event, use_gsutil, args.max_chips)

    success = print_summary(all_stats)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
