"""
Feature engineering pipeline for the ML-IDS project.

Includes zero-variance removal, high-correlation pruning, mutual-information
feature selection, domain-specific derived features, and an end-to-end
``full_feature_pipeline`` function.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.config import (
    CORRELATION_THRESHOLD,
    DROP_FEATURES,
    LABEL_COLUMN,
    N_TOP_FEATURES,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────
#  Constant (zero-variance) feature removal
# ──────────────────────────────────────────────────────

def remove_constant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop features with zero variance (constant across all rows).

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (should **not** include the label column).

    Returns
    -------
    pd.DataFrame
        DataFrame with constant columns removed.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    constant_cols = [col for col in numeric_df.columns if numeric_df[col].nunique() <= 1]

    if constant_cols:
        logger.info(
            "Removing %d constant feature(s): %s",
            len(constant_cols), constant_cols,
        )
        df = df.drop(columns=constant_cols)
    else:
        logger.info("No constant features found.")

    return df


# ──────────────────────────────────────────────────────
#  Highly-correlated feature removal
# ──────────────────────────────────────────────────────

def remove_correlated_features(
    df: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> pd.DataFrame:
    """Drop one of each pair of features whose absolute Pearson correlation
    exceeds *threshold*.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (numeric columns only).
    threshold : float, optional
        Correlation ceiling.  Defaults to ``config.CORRELATION_THRESHOLD``.

    Returns
    -------
    pd.DataFrame
        DataFrame with redundant columns removed.
    """
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        logger.warning("No numeric columns — skipping correlation check.")
        return df

    logger.info(
        "Computing correlation matrix for %d numeric features (threshold=%.2f) …",
        len(numeric_df.columns), threshold,
    )

    corr_matrix = numeric_df.corr().abs()

    # Upper triangle (exclude diagonal)
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )

    to_drop: List[str] = []
    for col in upper.columns:
        if any(upper[col] > threshold):
            # Only drop if not already scheduled
            if col not in to_drop:
                to_drop.append(col)

    if to_drop:
        logger.info(
            "Dropping %d highly-correlated feature(s): %s",
            len(to_drop), to_drop,
        )
        df = df.drop(columns=to_drop)
    else:
        logger.info("No features exceed the correlation threshold.")

    return df


# ──────────────────────────────────────────────────────
#  Mutual-information feature selection
# ──────────────────────────────────────────────────────

def select_top_features(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    n_features: int = N_TOP_FEATURES,
) -> Tuple[List[str], Dict[str, float]]:
    """Rank features by mutual information and return the top *n_features*.

    Parameters
    ----------
    X : pd.DataFrame
        Numeric feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    n_features : int, optional
        How many top features to keep.  Defaults to ``config.N_TOP_FEATURES``.

    Returns
    -------
    tuple[list[str], dict[str, float]]
        - Sorted list of selected feature names (highest MI first).
        - Dict mapping every feature name → its MI score.
    """
    # Ensure numeric only
    X_numeric = X.select_dtypes(include=[np.number])
    if X_numeric.empty:
        logger.warning("No numeric features available for selection.")
        return [], {}

    # Replace any remaining inf/NaN so MI can run
    X_clean = X_numeric.replace([np.inf, -np.inf], np.nan).fillna(0)

    logger.info(
        "Computing mutual information for %d features (selecting top %d) …",
        len(X_clean.columns), n_features,
    )

    mi_scores = mutual_info_classif(
        X_clean, y, discrete_features=False, random_state=RANDOM_STATE,
    )

    mi_dict: Dict[str, float] = {
        col: float(score) for col, score in zip(X_clean.columns, mi_scores)
    }

    # Sort descending
    sorted_features = sorted(mi_dict.items(), key=lambda kv: kv[1], reverse=True)

    # Clamp n_features
    n_features = min(n_features, len(sorted_features))
    selected_names = [name for name, _ in sorted_features[:n_features]]

    # Log top features
    logger.info("Top %d features by mutual information:", n_features)
    for rank, (name, score) in enumerate(sorted_features[:n_features], start=1):
        logger.info("  %3d. %-40s  MI=%.6f", rank, name, score)

    importance_scores = {name: score for name, score in sorted_features}
    return selected_names, importance_scores


# ──────────────────────────────────────────────────────
#  Derived / engineered features
# ──────────────────────────────────────────────────────

_SAFE_DIV_EPS = 1e-9  # Avoid division by zero


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific derived features from raw network flow columns.

    New features (created only when the required source columns exist):
    - ``bytes_per_packet``      – total bytes / total packets
    - ``fwd_bytes_per_packet``  – fwd bytes / fwd packets
    - ``bwd_bytes_per_packet``  – bwd bytes / bwd packets
    - ``packet_rate``           – total packets / flow duration
    - ``byte_rate``             – total bytes / flow duration
    - ``fwd_bwd_packet_ratio``  – fwd packets / bwd packets
    - ``fwd_bwd_byte_ratio``    – fwd bytes / bwd bytes
    - ``avg_packet_size_ratio`` – avg fwd segment size / avg bwd segment size
    - ``flag_total``            – sum of all TCP flag counts
    - ``syn_ratio``             – SYN flags / flag_total
    - ``fin_ratio``             – FIN flags / flag_total
    - ``rst_ratio``             – RST flags / flag_total
    - ``psh_ratio``             – PSH flags / flag_total
    - ``ack_ratio``             – ACK flags / flag_total
    - ``urg_ratio``             – URG flags / flag_total

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with original network-flow columns (column names are
        expected to match the CICIDS2017 schema *after* whitespace stripping).

    Returns
    -------
    pd.DataFrame
        DataFrame with new columns appended.
    """
    df = df.copy()
    cols = set(df.columns)

    created: List[str] = []

    # ── Helper ────────────────────────────────────
    def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
        return num / den.replace(0, _SAFE_DIV_EPS)

    def _maybe(col_name: str) -> bool:
        return col_name in cols

    # ── Bytes-per-packet ratios ───────────────────
    if _maybe("Total Length of Fwd Packets") and _maybe("Total Fwd Packets"):
        df["fwd_bytes_per_packet"] = _safe_div(
            df["Total Length of Fwd Packets"], df["Total Fwd Packets"]
        )
        created.append("fwd_bytes_per_packet")

    if _maybe("Total Length of Bwd Packets") and _maybe("Total Backward Packets"):
        df["bwd_bytes_per_packet"] = _safe_div(
            df["Total Length of Bwd Packets"], df["Total Backward Packets"]
        )
        created.append("bwd_bytes_per_packet")

    # Total bytes / total packets
    if _maybe("Total Length of Fwd Packets") and _maybe("Total Length of Bwd Packets"):
        total_bytes = df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]
    else:
        total_bytes = None

    if _maybe("Total Fwd Packets") and _maybe("Total Backward Packets"):
        total_pkts = df["Total Fwd Packets"] + df["Total Backward Packets"]
    else:
        total_pkts = None

    if total_bytes is not None and total_pkts is not None:
        df["bytes_per_packet"] = _safe_div(total_bytes, total_pkts)
        created.append("bytes_per_packet")

    # ── Rate features ────────────────────────────
    if _maybe("Flow Duration"):
        duration = df["Flow Duration"].replace(0, _SAFE_DIV_EPS)
        if total_pkts is not None:
            df["packet_rate"] = total_pkts / duration
            created.append("packet_rate")
        if total_bytes is not None:
            df["byte_rate"] = total_bytes / duration
            created.append("byte_rate")

    # ── Fwd / bwd ratios ─────────────────────────
    if _maybe("Total Fwd Packets") and _maybe("Total Backward Packets"):
        df["fwd_bwd_packet_ratio"] = _safe_div(
            df["Total Fwd Packets"], df["Total Backward Packets"]
        )
        created.append("fwd_bwd_packet_ratio")

    if _maybe("Total Length of Fwd Packets") and _maybe("Total Length of Bwd Packets"):
        df["fwd_bwd_byte_ratio"] = _safe_div(
            df["Total Length of Fwd Packets"], df["Total Length of Bwd Packets"]
        )
        created.append("fwd_bwd_byte_ratio")

    if _maybe("Avg Fwd Segment Size") and _maybe("Avg Bwd Segment Size"):
        df["avg_packet_size_ratio"] = _safe_div(
            df["Avg Fwd Segment Size"], df["Avg Bwd Segment Size"]
        )
        created.append("avg_packet_size_ratio")

    # ── TCP flag ratios ──────────────────────────
    flag_cols_map = {
        "SYN Flag Count": "syn_ratio",
        "FIN Flag Count": "fin_ratio",
        "RST Flag Count": "rst_ratio",
        "PSH Flag Count": "psh_ratio",
        "ACK Flag Count": "ack_ratio",
        "URG Flag Count": "urg_ratio",
    }
    available_flag_cols = [c for c in flag_cols_map if _maybe(c)]

    if available_flag_cols:
        df["flag_total"] = df[available_flag_cols].sum(axis=1)
        created.append("flag_total")

        for src_col, ratio_name in flag_cols_map.items():
            if _maybe(src_col):
                df[ratio_name] = _safe_div(df[src_col], df["flag_total"])
                created.append(ratio_name)

    if created:
        logger.info("Engineered %d new feature(s): %s", len(created), created)
    else:
        logger.warning(
            "No derived features could be created — source columns may be "
            "missing or renamed."
        )

    return df


# ──────────────────────────────────────────────────────
#  Full feature pipeline
# ──────────────────────────────────────────────────────

def full_feature_pipeline(
    df: pd.DataFrame,
    y: Optional[Union[pd.Series, np.ndarray]] = None,
    n_features: int = N_TOP_FEATURES,
) -> Tuple[pd.DataFrame, Optional[List[str]], Optional[Dict[str, float]]]:
    """Run the complete feature engineering pipeline.

    Pipeline stages:
    1. Drop identifier / non-feature columns (``config.DROP_FEATURES``).
    2. Keep only numeric columns.
    3. Engineer domain-specific derived features.
    4. Remove constant (zero-variance) features.
    5. Remove highly-correlated features.
    6. (Optional) Select top features by mutual information — requires *y*.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (may include the label column — it will be excluded
        from feature processing).
    y : pd.Series or np.ndarray, optional
        Target vector.  Required for the mutual-information selection step.
        If ``None``, feature selection is skipped.
    n_features : int, optional
        Number of top features to retain.  Defaults to
        ``config.N_TOP_FEATURES``.

    Returns
    -------
    tuple[pd.DataFrame, list[str] | None, dict[str, float] | None]
        - Processed feature DataFrame.
        - List of selected feature names (``None`` if *y* was not provided).
        - Dict of MI importance scores (``None`` if *y* was not provided).
    """
    logger.info("═══ Starting full feature engineering pipeline ═══")

    df = df.copy()

    # 1. Drop identifiers and label column
    label_col = LABEL_COLUMN.strip()
    if label_col not in df.columns and LABEL_COLUMN in df.columns:
        label_col = LABEL_COLUMN

    cols_to_drop = []
    for feat in DROP_FEATURES:
        stripped = feat.strip()
        if stripped in df.columns:
            cols_to_drop.append(stripped)
        elif feat in df.columns:
            cols_to_drop.append(feat)

    # Also drop label-related columns to avoid leakage
    for lbl in [label_col, "label"]:
        if lbl in df.columns:
            cols_to_drop.append(lbl)

    cols_to_drop = list(set(cols_to_drop))
    if cols_to_drop:
        logger.info("Dropping %d identifier / label column(s): %s", len(cols_to_drop), cols_to_drop)
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

    # 2. Keep numeric only
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        logger.warning("Dropping %d non-numeric column(s): %s", len(non_numeric), non_numeric)
        df = df.select_dtypes(include=[np.number])

    logger.info("Numeric feature matrix: %d columns", len(df.columns))

    # 3. Engineer derived features
    df = engineer_features(df)

    # 4. Remove constant features
    df = remove_constant_features(df)

    # 5. Remove highly-correlated features
    df = remove_correlated_features(df)

    # 6. Feature selection (if labels are provided)
    selected_names: Optional[List[str]] = None
    importance_scores: Optional[Dict[str, float]] = None

    if y is not None:
        selected_names, importance_scores = select_top_features(df, y, n_features=n_features)
        if selected_names:
            df = df[selected_names]
            logger.info("Feature matrix after selection: %d columns", len(df.columns))
    else:
        logger.info("No target vector provided — skipping mutual-information selection.")

    logger.info("═══ Feature engineering pipeline complete — %d features ═══", len(df.columns))
    return df, selected_names, importance_scores
