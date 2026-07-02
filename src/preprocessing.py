"""
Preprocessing pipeline for the ML-IDS project.

Provides cleaning, label encoding (binary / multi-class), class-imbalance
handling (SMOTE or class-weight), feature scaling, and an end-to-end
``prepare_data`` convenience function.
"""

import logging
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from src.config import (
    BINARY_LABELS,
    CLASS_WEIGHT,
    CORRELATION_THRESHOLD,
    DROP_FEATURES,
    LABEL_COLUMN,
    NORMAL_LABEL,
    RANDOM_STATE,
    SCALER_TYPE,
    TEST_SIZE,
    USE_SMOTE,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────
#  Cleaning
# ──────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove NaN, infinity, and duplicate rows from the dataset.

    Processing order:
    1. Replace +/-inf with NaN.
    2. Drop rows that contain any NaN.
    3. Drop duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame
        Raw (or partially processed) dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset with the index reset.
    """
    initial_rows = len(df)
    logger.info("Cleaning data — starting with %d rows …", initial_rows)

    # 1. Replace inf / -inf with NaN
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = int(np.isinf(df[numeric_cols].values).sum()) if len(numeric_cols) > 0 else 0
    if inf_count > 0:
        df = df.copy()
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        logger.info("  Replaced %d infinity value(s) with NaN.", inf_count)

    # 2. Drop rows with any NaN
    nan_rows = df.isnull().any(axis=1).sum()
    if nan_rows > 0:
        df = df.dropna()
        logger.info("  Dropped %d row(s) containing NaN.", nan_rows)

    # 3. Drop duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates()
        logger.info("  Dropped %d duplicate row(s).", dup_count)

    df = df.reset_index(drop=True)
    removed = initial_rows - len(df)
    logger.info(
        "Cleaning complete: %d → %d rows (%d removed, %.1f%%).",
        initial_rows, len(df), removed,
        (removed / initial_rows * 100) if initial_rows else 0,
    )
    return df


# ──────────────────────────────────────────────────────
#  Label encoding
# ──────────────────────────────────────────────────────

def encode_labels(
    df: pd.DataFrame,
    binary: bool = True,
) -> Tuple[pd.DataFrame, Optional[LabelEncoder]]:
    """Encode the label column as integers.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with the raw label column.
    binary : bool, optional
        If ``True`` (default), map BENIGN → 0, all attacks → 1.
        If ``False``, use ``LabelEncoder`` for multi-class labels.

    Returns
    -------
    tuple[pd.DataFrame, LabelEncoder | None]
        - The DataFrame with a new ``label`` column (int-encoded).
        - The fitted ``LabelEncoder`` (only for multi-class; ``None`` when
          *binary* is ``True``).
    """
    df = df.copy()

    # Resolve label column (may have leading whitespace in raw data)
    label_col = LABEL_COLUMN.strip()
    if label_col not in df.columns and LABEL_COLUMN in df.columns:
        label_col = LABEL_COLUMN

    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{LABEL_COLUMN}' (or '{LABEL_COLUMN.strip()}') "
            "not found in the DataFrame."
        )

    # Strip whitespace from label values
    raw_labels = df[label_col].astype(str).str.strip()

    if binary:
        df["label"] = raw_labels.apply(lambda x: 0 if x == NORMAL_LABEL else 1)
        n_normal = (df["label"] == 0).sum()
        n_attack = (df["label"] == 1).sum()
        logger.info(
            "Binary encoding: %d normal (%.1f%%), %d attack (%.1f%%)",
            n_normal, n_normal / len(df) * 100,
            n_attack, n_attack / len(df) * 100,
        )
        return df, None

    # Multi-class encoding
    le = LabelEncoder()
    df["label"] = le.fit_transform(raw_labels)
    logger.info(
        "Multi-class encoding: %d unique classes — %s",
        len(le.classes_), list(le.classes_),
    )
    return df, le


# ──────────────────────────────────────────────────────
#  Class imbalance
# ──────────────────────────────────────────────────────

def handle_class_imbalance(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    method: str = "class_weight",
) -> Tuple[Any, Any, Optional[Dict[int, float]]]:
    """Handle class imbalance via SMOTE resampling or class-weight computation.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Feature matrix.
    y : pd.Series or np.ndarray
        Target vector.
    method : {'smote', 'class_weight'}
        Strategy to use.

    Returns
    -------
    tuple[X, y, class_weights]
        - Resampled *X* and *y* (unchanged when *method* is ``'class_weight'``).
        - ``class_weights`` dict mapping class int → weight (``None`` when
          *method* is ``'smote'``).
    """
    method = method.lower().strip()

    if method == "smote":
        logger.info("Applying SMOTE resampling …")
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError as exc:
            raise ImportError(
                "imblearn is required for SMOTE. Install it with: "
                "pip install imbalanced-learn"
            ) from exc

        smote = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = smote.fit_resample(X, y)
        logger.info(
            "SMOTE complete: %d → %d samples.", len(y), len(y_res),
        )
        return X_res, y_res, None

    if method == "class_weight":
        logger.info("Computing class weights …")
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))
        class_weights = {int(cls): float(w) for cls, w in zip(classes, weights)}
        logger.info("Class weights: %s", class_weights)
        return X, y, class_weights

    raise ValueError(
        f"Unknown imbalance method '{method}'. Choose 'smote' or 'class_weight'."
    )


# ──────────────────────────────────────────────────────
#  Feature scaling
# ──────────────────────────────────────────────────────

def scale_features(
    X_train: Union[pd.DataFrame, np.ndarray],
    X_test: Union[pd.DataFrame, np.ndarray],
    method: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, Union[StandardScaler, MinMaxScaler]]:
    """Scale features using StandardScaler or MinMaxScaler.

    The scaler is fit on *X_train* only to avoid data leakage.

    Parameters
    ----------
    X_train : pd.DataFrame or np.ndarray
        Training features.
    X_test : pd.DataFrame or np.ndarray
        Test features.
    method : {'standard', 'minmax'}
        Scaling strategy.  Defaults to ``config.SCALER_TYPE`` when called
        from ``prepare_data``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, scaler]
        Scaled training set, scaled test set, and the fitted scaler.
    """
    method = method.lower().strip()
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler method '{method}'. Choose 'standard' or 'minmax'.")

    logger.info("Scaling features with %s …", type(scaler).__name__)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logger.info("Scaling complete.")
    return X_train_scaled, X_test_scaled, scaler


# ──────────────────────────────────────────────────────
#  End-to-end pipeline
# ──────────────────────────────────────────────────────

def prepare_data(
    df: pd.DataFrame,
    binary: bool = True,
    test_size: float = TEST_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           Union[StandardScaler, MinMaxScaler], Optional[LabelEncoder]]:
    """Run the full preprocessing pipeline on a raw DataFrame.

    Pipeline stages:
    1. Clean (NaN / inf / duplicates)
    2. Encode labels
    3. Drop identifier columns (``config.DROP_FEATURES``)
    4. Train / test split
    5. Scale features

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset (e.g. from ``data_loader.load_dataset``).
    binary : bool, optional
        Binary (default) or multi-class label encoding.
    test_size : float, optional
        Fraction of data reserved for testing. Defaults to
        ``config.TEST_SIZE``.

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test, scaler, label_encoder)``
    """
    logger.info("═══ Starting full preprocessing pipeline ═══")

    # 1. Clean
    df = clean_data(df)

    # 2. Encode labels
    df, label_encoder = encode_labels(df, binary=binary)

    # 3. Separate features & target
    y = df["label"]

    # Resolve label column name (stripped)
    label_col = LABEL_COLUMN.strip()
    if label_col not in df.columns and LABEL_COLUMN in df.columns:
        label_col = LABEL_COLUMN

    cols_to_drop = ["label"]
    if label_col in df.columns:
        cols_to_drop.append(label_col)

    # Also drop identifier / non-feature columns from config
    for feat in DROP_FEATURES:
        stripped = feat.strip()
        if stripped in df.columns:
            cols_to_drop.append(stripped)
        elif feat in df.columns:
            cols_to_drop.append(feat)

    cols_to_drop = list(set(cols_to_drop))  # deduplicate
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

    # Keep only numeric features
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        logger.warning("Dropping %d non-numeric column(s): %s", len(non_numeric), non_numeric)
        X = X.select_dtypes(include=[np.number])

    logger.info("Feature matrix: %d samples × %d features", len(X), len(X.columns))

    # 4. Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(
        "Train / test split: %d train, %d test (%.0f%% / %.0f%%)",
        len(X_train), len(X_test),
        (1 - test_size) * 100, test_size * 100,
    )

    # 5. Scale
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, method=SCALER_TYPE,
    )

    logger.info("═══ Preprocessing pipeline complete ═══")
    return X_train_scaled, X_test_scaled, np.asarray(y_train), np.asarray(y_test), scaler, label_encoder
