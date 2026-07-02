"""
Data loading utilities for the ML-IDS project.

Handles downloading (with manual-download fallback), loading, concatenating,
and sampling the CICIDS2017 dataset CSVs.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    CICIDS2017_FILES,
    DATA_DIR,
    LABEL_COLUMN,
    NORMAL_LABEL,
    SAMPLE_SIZE,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────
#  Download / verify helpers
# ──────────────────────────────────────────────────────

def download_cicids2017(data_dir: Optional[Union[str, Path]] = None) -> Path:
    """Download (or verify the existence of) CICIDS2017 CSV files.

    Since direct download URLs for CICIDS2017 are unreliable and often
    require authentication, this function checks for local files and
    provides clear manual-download instructions when they are missing.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory that should contain the CSV files.
        Defaults to ``config.DATA_DIR``.

    Returns
    -------
    Path
        The resolved data directory.

    Raises
    ------
    FileNotFoundError
        If any expected CSV file is missing after the check.
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    missing_files: List[str] = []
    found_files: List[str] = []

    logger.info("Checking for CICIDS2017 dataset files in %s …", data_dir)

    for fname in tqdm(CICIDS2017_FILES, desc="Verifying dataset files"):
        fpath = data_dir / fname
        if fpath.is_file():
            size_mb = fpath.stat().st_size / (1024 * 1024)
            logger.debug("  ✓ %s (%.1f MB)", fname, size_mb)
            found_files.append(fname)
        else:
            logger.warning("  ✗ Missing: %s", fname)
            missing_files.append(fname)

    if found_files:
        logger.info("Found %d / %d expected files.", len(found_files), len(CICIDS2017_FILES))

    if missing_files:
        instructions = (
            "\n"
            "═══════════════════════════════════════════════════════════════\n"
            "  MANUAL DOWNLOAD REQUIRED\n"
            "═══════════════════════════════════════════════════════════════\n"
            "  The CICIDS2017 dataset cannot be auto-downloaded because\n"
            "  the official mirrors frequently change or require\n"
            "  authentication.\n"
            "\n"
            "  Steps:\n"
            "  1. Visit https://www.unb.ca/cic/datasets/ids-2017.html\n"
            "  2. Download the MachineLearningCSV.zip archive.\n"
            "  3. Extract the CSV files into:\n"
            f"     {data_dir}\n"
            "\n"
            "  Missing files:\n"
        )
        for mf in missing_files:
            instructions += f"     • {mf}\n"
        instructions += (
            "\n"
            "═══════════════════════════════════════════════════════════════"
        )
        logger.error(instructions)
        raise FileNotFoundError(
            f"{len(missing_files)} CICIDS2017 CSV file(s) missing from {data_dir}. "
            "See log output above for manual download instructions."
        )

    logger.info("All CICIDS2017 dataset files are present.")
    return data_dir


# ──────────────────────────────────────────────────────
#  Loading & concatenation
# ──────────────────────────────────────────────────────

def load_dataset(
    data_dir: Optional[Union[str, Path]] = None,
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Load all CICIDS2017 CSV files and concatenate into one DataFrame.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory containing the CSV files.  Defaults to ``config.DATA_DIR``.
    sample_size : int, optional
        If provided, return a stratified random sample of this many rows
        (stratified on the label column).  Defaults to ``config.SAMPLE_SIZE``
        if ``None`` is passed explicitly.

    Returns
    -------
    pd.DataFrame
        Combined dataset.
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    sample_size = sample_size if sample_size is not None else SAMPLE_SIZE

    # Discover CSV files ─ use the expected list, but fall back to globbing
    csv_files: List[Path] = []
    for fname in CICIDS2017_FILES:
        fpath = data_dir / fname
        if fpath.is_file():
            csv_files.append(fpath)

    # Fallback: pick up any CSV not in the expected list
    if not csv_files:
        csv_files = sorted(data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {data_dir}.  "
                "Run download_cicids2017() first or place files manually."
            )
        logger.warning(
            "None of the expected CICIDS2017 filenames were found; "
            "loading %d CSV file(s) discovered by glob.", len(csv_files)
        )

    logger.info("Loading %d CSV file(s) from %s …", len(csv_files), data_dir)

    frames: List[pd.DataFrame] = []
    for csv_path in tqdm(csv_files, desc="Loading CSV files"):
        try:
            df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)
            # Strip whitespace from column names (CICIDS2017 has leading spaces)
            df.columns = df.columns.str.strip()
            rows_loaded = len(df)
            frames.append(df)
            logger.debug("  Loaded %s — %d rows, %d cols", csv_path.name, rows_loaded, len(df.columns))
        except Exception as exc:
            logger.error("  Failed to load %s: %s", csv_path.name, exc)
            continue

    if not frames:
        raise RuntimeError("All CSV files failed to load.  Check logs for details.")

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "Combined dataset: %d rows × %d columns (%.1f MB in memory)",
        len(combined),
        len(combined.columns),
        combined.memory_usage(deep=True).sum() / (1024 * 1024),
    )

    # ── Stratified sampling ────────────────────────
    if sample_size is not None and sample_size < len(combined):
        combined = _stratified_sample(combined, sample_size)

    return combined


def _stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return a stratified sample of *n* rows from *df*.

    Stratification is performed on the label column.  Classes with fewer
    rows than their proportional share are included in full.

    Parameters
    ----------
    df : pd.DataFrame
        The full dataset.
    n : int
        Desired number of rows.

    Returns
    -------
    pd.DataFrame
        Stratified subset.
    """
    label_col = LABEL_COLUMN.strip()
    # Try both stripped and original column name
    if label_col not in df.columns and LABEL_COLUMN in df.columns:
        label_col = LABEL_COLUMN

    if label_col not in df.columns:
        logger.warning(
            "Label column '%s' not found — falling back to uniform random sampling.",
            label_col,
        )
        return df.sample(n=n, random_state=42).reset_index(drop=True)

    logger.info("Taking a stratified sample of %d rows (label column: '%s') …", n, label_col)

    class_counts = df[label_col].value_counts()
    class_fractions = class_counts / len(df)

    samples: List[pd.DataFrame] = []
    remaining = n

    for cls in class_counts.index:
        cls_df = df[df[label_col] == cls]
        desired = max(1, int(round(class_fractions[cls] * n)))
        actual = min(desired, len(cls_df), remaining)
        if actual <= 0:
            continue
        samples.append(cls_df.sample(n=actual, random_state=42))
        remaining -= actual
        if remaining <= 0:
            break

    sampled = pd.concat(samples, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    logger.info("Stratified sample: %d rows", len(sampled))
    return sampled


# ──────────────────────────────────────────────────────
#  Dataset introspection
# ──────────────────────────────────────────────────────

def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a summary dictionary describing the given DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to describe.

    Returns
    -------
    dict
        Keys:
        - ``shape``            – (rows, cols) tuple
        - ``columns``          – list of column names
        - ``dtypes``           – dict mapping column name → dtype string
        - ``missing_values``   – dict mapping column name → count of NaNs
        - ``label_distribution`` – dict mapping label → count (if label column exists)
        - ``memory_usage_mb``  – total memory in megabytes
        - ``numeric_columns``  – count of numeric columns
        - ``inf_values``       – count of +/-inf across all numeric columns
    """
    info: Dict[str, Any] = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": df.isnull().sum().to_dict(),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "numeric_columns": len(df.select_dtypes(include=[np.number]).columns),
    }

    # Infinity count across numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    info["inf_values"] = int(np.isinf(numeric_df.values).sum()) if len(numeric_df.columns) > 0 else 0

    # Label distribution
    label_col = LABEL_COLUMN.strip()
    if label_col not in df.columns and LABEL_COLUMN in df.columns:
        label_col = LABEL_COLUMN
    if label_col in df.columns:
        info["label_distribution"] = df[label_col].value_counts().to_dict()
    else:
        info["label_distribution"] = {}

    # Pretty-print to log
    logger.info("Dataset info:")
    logger.info("  Shape        : %s", info["shape"])
    logger.info("  Memory       : %.2f MB", info["memory_usage_mb"])
    logger.info("  Numeric cols : %d", info["numeric_columns"])
    logger.info("  Inf values   : %d", info["inf_values"])
    total_missing = sum(info["missing_values"].values())
    logger.info("  Missing vals : %d", total_missing)
    if info["label_distribution"]:
        logger.info("  Label distribution:")
        for label, count in sorted(info["label_distribution"].items(), key=lambda x: -x[1]):
            logger.info("    %-30s %d", label, count)

    return info
