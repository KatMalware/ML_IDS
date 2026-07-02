"""
End-to-end training pipeline for ML-IDS.

Orchestrates data loading, preprocessing, model training, evaluation,
and persistence.  Designed to work even when ``data_loader``,
``preprocessing``, and ``feature_engineering`` modules are not yet
available by falling back to minimal inline logic.
"""

import json
import logging
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import (
    ATTACK_CATEGORIES,
    BINARY_LABELS,
    CORRELATION_THRESHOLD,
    DATA_DIR,
    DROP_FEATURES,
    LABEL_COLUMN,
    MODELS_DIR,
    N_TOP_FEATURES,
    NORMAL_LABEL,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SCALER_TYPE,
    TEST_SIZE,
)
from .evaluation import compare_models, evaluate_model, plot_confusion_matrix
from .models import MODEL_REGISTRY, get_model

logger = logging.getLogger(__name__)


# ── Optional imports (graceful fallback) ─────────────────────────────
_data_loader = None
_preprocessing = None
_feature_engineering = None

try:
    from .data_loader import load_cicids2017 as _load_cicids2017

    _data_loader = _load_cicids2017
except ImportError:
    logger.debug("data_loader module not found; using inline CSV loader.")

try:
    from .preprocessing import prepare_data as _preprocess_data

    _preprocessing = _preprocess_data
except ImportError:
    logger.debug("preprocessing module not found; using inline fallback.")

try:
    from .feature_engineering import engineer_features as _engineer_features

    _feature_engineering = _engineer_features
except ImportError:
    logger.debug("feature_engineering module not found; skipping feature engineering.")


# ═══════════════════════════════════════════════════════════════════════
#  Inline fallback helpers
# ═══════════════════════════════════════════════════════════════════════
def _load_data_fallback(data_dir: Path) -> pd.DataFrame:
    """Load and concatenate all CSVs in *data_dir*."""
    csv_files = sorted(glob(str(data_dir / "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    frames = []
    for f in csv_files:
        logger.info("Loading %s …", Path(f).name)
        df = pd.read_csv(f, low_memory=False, encoding="utf-8")
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows from %d files.", len(combined), len(csv_files))
    return combined


def _preprocess_fallback(
    df: pd.DataFrame,
    binary: bool = True,
    sample_size: Optional[int] = None,
) -> tuple:
    """Minimal preprocessing: clean, encode, split, scale."""
    # --- Subsample ----
    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
        logger.info("Subsampled to %d rows.", sample_size)

    # --- Drop identifier features ---
    cols_to_drop = [c for c in DROP_FEATURES if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    # --- Replace inf, drop NaN ---
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    logger.info("Shape after cleaning: %s", df.shape)

    # --- Encode labels ---
    label_col = LABEL_COLUMN if LABEL_COLUMN in df.columns else df.columns[-1]
    y_raw = df[label_col].astype(str).str.strip()
    X = df.drop(columns=[label_col])

    # Ensure all feature columns are numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    if binary:
        y = (y_raw != NORMAL_LABEL).astype(int).values
        label_names = ["Normal", "Attack"]
    else:
        # Map through ATTACK_CATEGORIES for grouped multiclass, then encode
        y_mapped = y_raw.map(ATTACK_CATEGORIES).fillna("Other")
        le = LabelEncoder()
        y = le.fit_transform(y_mapped)
        label_names = list(le.classes_)

    # --- Train / test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train: %d  Test: %d", len(X_train), len(X_test))

    # --- Scale ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    feature_names = list(X.columns)

    return X_train, X_test, y_train, y_test, label_names, feature_names, scaler


# ═══════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═══════════════════════════════════════════════════════════════════════
def train_pipeline(
    data_dir: Optional[str] = None,
    models: Optional[List[str]] = None,
    binary: bool = True,
    sample_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the full ML-IDS training pipeline.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory containing the CSV data files.
        Defaults to ``config.DATA_DIR``.
    models : list of str, optional
        Model keys to train (subset of ``MODEL_REGISTRY``).
        Defaults to ``['rf', 'xgboost', 'lightgbm', 'autoencoder']``.
    binary : bool
        If *True* perform binary (Normal/Attack) classification;
        otherwise grouped multi-class.
    sample_size : int, optional
        Subsample the dataset for faster experimentation.

    Returns
    -------
    dict
        ``trained_models``, ``results``, ``comparison``, ``best_model``,
        ``label_names``, ``feature_names``.
    """
    if models is None:
        models = ["rf", "xgboost", "lightgbm", "autoencoder"]
    if data_dir is None:
        data_dir = DATA_DIR
    data_dir = Path(data_dir)

    logger.info("=" * 60)
    logger.info("  ML-IDS TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info("Data dir  : %s", data_dir)
    logger.info("Models    : %s", models)
    logger.info("Binary    : %s", binary)
    logger.info("Sample    : %s", sample_size or "full dataset")

    # ── 1. Load data ─────────────────────────────────────────────────
    logger.info("Step 1/7 — Loading data …")
    if _data_loader is not None:
        df = _data_loader(data_dir)
    else:
        df = _load_data_fallback(data_dir)

    # --- ALIGN WITH LIVE CAPTURE FEATURES ---
    logger.info("Aligning dataset features with live capture capabilities...")
    feature_map = {
        "Flow Duration": "flow_duration",
        "Total Fwd Packets": "total_fwd_packets",
        "Total Backward Packets": "total_bwd_packets",
        "Fwd Packet Length Mean": "fwd_packet_length_mean",
        "Fwd Packet Length Std": "fwd_packet_length_std",
        "Fwd Packet Length Max": "fwd_packet_length_max",
        "Fwd Packet Length Min": "fwd_packet_length_min",
        "Bwd Packet Length Mean": "bwd_packet_length_mean",
        "Bwd Packet Length Std": "bwd_packet_length_std",
        "Bwd Packet Length Max": "bwd_packet_length_max",
        "Bwd Packet Length Min": "bwd_packet_length_min",
        "Flow Bytes/s": "flow_bytes_per_s",
        "Flow Packets/s": "flow_packets_per_s",
        "Fwd IAT Mean": "fwd_iat_mean",
        "Bwd IAT Mean": "bwd_iat_mean",
        "SYN Flag Count": "syn_flag_count",
        "FIN Flag Count": "fin_flag_count",
        "RST Flag Count": "rst_flag_count",
        "PSH Flag Count": "psh_flag_count",
        "ACK Flag Count": "ack_flag_count",
        "URG Flag Count": "urg_flag_count",
    }
    df.columns = df.columns.str.strip()
    cols_to_keep = list(feature_map.keys())
    if "Label" in df.columns:
        cols_to_keep.append("Label")
    
    # Filter and rename
    df = df[[c for c in cols_to_keep if c in df.columns]].rename(columns=feature_map)
    # ----------------------------------------

    # ── 2. Feature engineering (optional) ────────────────────────────
    logger.info("Step 2/7 — Feature engineering …")
    if _feature_engineering is not None:
        try:
            df = _feature_engineering(df)
        except Exception:
            logger.warning("Feature engineering failed; continuing with raw features.")

    # ── 3. Preprocess ────────────────────────────────────────────────
    logger.info("Step 3/7 — Preprocessing …")
    if _preprocessing is not None:
        try:
            result = _preprocessing(df)
            # prepare_data returns: (X_train, X_test, y_train, y_test, scaler, label_encoder)
            X_train, X_test, y_train, y_test = result[:4]
            scaler = result[4] if len(result) > 4 else None
            label_encoder = result[5] if len(result) > 5 else None
            label_names = None
            feature_names = None
        except Exception:
            logger.warning("Preprocessing module failed; falling back.")
            (
                X_train, X_test, y_train, y_test,
                label_names, feature_names, scaler,
            ) = _preprocess_fallback(df, binary=binary, sample_size=sample_size)
    else:
        (
            X_train, X_test, y_train, y_test,
            label_names, feature_names, scaler,
        ) = _preprocess_fallback(df, binary=binary, sample_size=sample_size)

    if label_names is None:
        label_names = [str(c) for c in sorted(set(y_train))]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    # ── 4. Train models ──────────────────────────────────────────────
    logger.info("Step 4/7 — Training models …")
    trained_models: Dict[str, Any] = {}
    all_results: Dict[str, Dict[str, Any]] = {}

    for model_key in models:
        logger.info("--- Training %s ---", model_key)
        try:
            ModelClass = get_model(model_key)
            model = ModelClass()

            if model_key == "autoencoder":
                # Train on normal traffic only
                normal_mask = y_train == 0
                X_normal = X_train[normal_mask]
                if len(X_normal) == 0:
                    logger.warning("No normal samples found; skipping autoencoder.")
                    continue
                model.train(X_normal)
            elif model_key == "xgboost":
                model.train(
                    X_train, y_train, eval_set=[(X_test, y_test)]
                )
            else:
                model.train(X_train, y_train)

            trained_models[model_key] = model

        except Exception:
            logger.exception("Failed to train %s — skipping.", model_key)
            continue

    if not trained_models:
        raise RuntimeError("No models were successfully trained.")

    # ── 5. Evaluate models ───────────────────────────────────────────
    logger.info("Step 5/7 — Evaluating models …")
    for model_key, model in trained_models.items():
        try:
            if model_key == "autoencoder":
                y_pred = model.classify(X_test)
                results = evaluate_model(model, X_test, y_test, model_name=model_key)
            else:
                results = evaluate_model(model, X_test, y_test, model_name=model_key)

            all_results[model_key] = results

            # Confusion matrix
            plot_confusion_matrix(
                y_test, results["y_pred"], label_names, model_key
            )

        except Exception:
            logger.exception("Failed to evaluate %s.", model_key)

    # ── 6. Compare models ────────────────────────────────────────────
    logger.info("Step 6/7 — Comparing models …")
    comparison_df = compare_models(all_results) if all_results else pd.DataFrame()

    # ── 7. Save best model ───────────────────────────────────────────
    logger.info("Step 7/7 — Saving best model …")
    best_model_name = None
    best_f1 = -1.0

    for name, res in all_results.items():
        if res.get("f1", 0) > best_f1:
            best_f1 = res["f1"]
            best_model_name = name

    if best_model_name is not None:
        best_model = trained_models[best_model_name]
        model_path = MODELS_DIR / f"best_model_{best_model_name}"
        try:
            best_model.save(str(model_path))
        except Exception:
            logger.exception("Failed to save best model.")

        # Persist metadata
        meta = {
            "best_model": best_model_name,
            "f1": best_f1,
            "accuracy": all_results[best_model_name].get("accuracy", 0),
            "binary": binary,
            "model_path": str(model_path),
        }
        meta_path = MODELS_DIR / "best_model_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info("Best model: %s (F1=%.4f) saved to %s", best_model_name, best_f1, model_path)

    # Also save the scaler
    if scaler is not None:
        scaler_path = MODELS_DIR / "scaler.joblib"
        joblib.dump(scaler, scaler_path)
        logger.info("Scaler saved to %s", scaler_path)

    logger.info("Pipeline complete.")
    return {
        "trained_models": trained_models,
        "results": all_results,
        "comparison": comparison_df,
        "best_model": best_model_name,
        "label_names": label_names,
        "feature_names": feature_names,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Load best model
# ═══════════════════════════════════════════════════════════════════════
def load_best_model(
    models_dir: Optional[str] = None,
) -> Any:
    """Load the best model saved by :func:`train_pipeline`.

    Parameters
    ----------
    models_dir : str or Path, optional
        Defaults to ``config.MODELS_DIR``.

    Returns
    -------
    object
        An instantiated model with weights loaded.
    """
    if models_dir is None:
        models_dir = MODELS_DIR
    models_dir = Path(models_dir)

    meta_path = models_dir / "best_model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No best_model_metadata.json found in {models_dir}. "
            "Run the training pipeline first."
        )

    with open(meta_path) as f:
        meta = json.load(f)

    model_name = meta["best_model"]
    model_path = meta["model_path"]

    logger.info("Loading best model: %s from %s", model_name, model_path)
    ModelClass = get_model(model_name)
    model = ModelClass()
    model.load(model_path)
    return model
