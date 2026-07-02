"""
Real-time flow classifier for the ML-IDS pipeline.

Loads a pre-trained model (scikit-learn / XGBoost / LightGBM / Keras) and
classifies aggregated network flows, assigning an attack type, confidence
score, and severity level to each prediction.  Alerts are persisted to a
JSON log consumed by the Streamlit dashboard.
"""

import sys
import json
import logging
import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any, Union

import numpy as np
import pandas as pd
import joblib

from src.rule_engine import RuleEngine
from src.alerting import AlertManager
from src.storage import StorageUnit

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALERT_LOG_FILE,
    ATTACK_CATEGORIES,
    NORMAL_LABEL,
    SEVERITY_THRESHOLDS,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


class RealTimeClassifier:
    """Classify network flows using a previously trained ML model.

    Supports scikit-learn–style estimators (joblib) as well as Keras
    models (``.h5`` / ``.keras``).
    """

    def __init__(
        self,
        model_path: str,
        scaler_path: Optional[str] = None,
        label_encoder_path: Optional[str] = None,
    ) -> None:
        """Load saved model, optional scaler, and optional label encoder.

        Args:
            model_path:        Path to the serialised model file.
            scaler_path:       Path to a fitted ``StandardScaler`` / ``MinMaxScaler``.
            label_encoder_path: Path to a fitted ``LabelEncoder``.

        Raises:
            FileNotFoundError: If any of the supplied paths do not exist.
        """
        self.model = self._load_model(model_path)
        self.scaler = self._load_artifact(scaler_path, "scaler") if scaler_path else None
        self.label_encoder = (
            self._load_artifact(label_encoder_path, "label encoder")
            if label_encoder_path
            else None
        )
        self.alert_history: List[Dict[str, Any]] = []
        
        # New Core IDS Components
        self.rule_engine = RuleEngine()
        self.alert_manager = AlertManager()
        self.storage_unit = StorageUnit()
        
        logger.info("RealTimeClassifier ready  model=%s", model_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_flow(self, flow_features: Union[dict, pd.DataFrame]) -> Dict[str, Any]:
        """Classify a single network flow.

        Args:
            flow_features: Feature dict **or** single-row DataFrame.

        Returns:
            Dictionary with keys:
                ``prediction``, ``confidence``, ``attack_type``,
                ``severity``, ``timestamp``.
        """
        if isinstance(flow_features, dict):
            df = pd.DataFrame([flow_features])
        elif isinstance(flow_features, pd.Series):
            df = flow_features.to_frame().T
        else:
            df = flow_features.copy()

        # Drop metadata columns that are not features
        meta_cols = {"src_ip", "dst_ip", "src_port", "dst_port", "protocol"}
        meta = {c: df[c].iloc[0] for c in meta_cols if c in df.columns}
        df = df.drop(columns=[c for c in meta_cols if c in df.columns], errors="ignore")

        # 1. Evaluate against Signature Database first
        rule_match = self.rule_engine.match(df)
        if rule_match:
            prediction_label = rule_match["attack_type"]
            confidence = rule_match["confidence"]
            logger.info(f"🔥 Signature match: {rule_match['rule_name']}")
        else:
            # Scale
            if self.scaler is not None:
                try:
                    if hasattr(self.scaler, "feature_names_in_"):
                        expected = list(self.scaler.feature_names_in_)
                        for c in expected:
                            if c not in df.columns:
                                df[c] = 0
                        df = df[expected]
                    scaled = self.scaler.transform(df)
                    df = pd.DataFrame(scaled, columns=df.columns, index=df.index)
                except Exception as e:
                    logger.debug(f"Scaler transform failed: {e} — using raw features")

            # 2. Predict with ML Engine
            prediction_label, confidence = self._predict(df)

            # Decode label
            if self.label_encoder is not None:
                try:
                    prediction_label = self.label_encoder.inverse_transform(
                        [int(prediction_label)]
                    )[0]
                except Exception:
                    logger.debug("Label encoder inverse_transform failed")
            else:
                # Binary fallback
                if str(prediction_label) == "0":
                    prediction_label = NORMAL_LABEL
                elif str(prediction_label) == "1":
                    prediction_label = "Attack"
                    
            # --- OLD HEURISTIC REMOVED: Now handled by RuleEngine ---

        prediction_str = str(prediction_label)
        attack_type = ATTACK_CATEGORIES.get(prediction_str, prediction_str)

        alert: Dict[str, Any] = {
            "prediction": prediction_str,
            "confidence": round(float(confidence), 4),
            "attack_type": attack_type,
            "severity": self._determine_severity(confidence),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **meta,
        }
        return alert

    def classify_batch(self, flows_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Classify every row in *flows_df*.

        Args:
            flows_df: DataFrame where each row is one flow's features.

        Returns:
            List of alert dictionaries (same schema as :meth:`classify_flow`).
        """
        results: List[Dict[str, Any]] = []
        for idx in range(len(flows_df)):
            row = flows_df.iloc[[idx]]
            result = self.classify_flow(row)
            results.append(result)
        return results

    def log_alert(self, alert: Dict[str, Any]) -> None:
        """Persist an alert to the SQLite database and send notifications."""
        self.alert_history.append(alert)
        
        # Write to SQLite DB
        self.storage_unit.log_alert(alert)
        
        # Send Desktop Notification if it's an attack
        if alert.get("prediction") != NORMAL_LABEL:
            self.alert_manager.notify(alert)

    def get_alert_history(self, n: int = 100) -> List[Dict[str, Any]]:
        """Return the most recent *n* alerts. Uses StorageUnit."""
        alerts = self.storage_unit.get_recent_alerts(limit=n)
        self.alert_history = alerts
        return alerts

    # ------------------------------------------------------------------
    # Severity mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _determine_severity(confidence: float) -> str:
        """Map a model confidence score to a human-readable severity level.

        Uses thresholds defined in ``config.SEVERITY_THRESHOLDS``.

        Args:
            confidence: Probability / confidence score in [0, 1].

        Returns:
            One of ``'CRITICAL'``, ``'HIGH'``, ``'MEDIUM'``, ``'LOW'``,
            or ``'INFO'``.
        """
        if confidence >= SEVERITY_THRESHOLDS["critical"]:
            return "CRITICAL"
        if confidence >= SEVERITY_THRESHOLDS["high"]:
            return "HIGH"
        if confidence >= SEVERITY_THRESHOLDS["medium"]:
            return "MEDIUM"
        if confidence >= SEVERITY_THRESHOLDS["low"]:
            return "LOW"
        return "INFO"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(path: str) -> Any:
        """Load a model from *path*, auto-detecting the format.

        Keras models (``.h5``, ``.keras``) are loaded via TensorFlow;
        everything else via joblib.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Model file not found: {p}")

        if p.suffix in (".h5", ".keras"):
            try:
                from tensorflow.keras.models import load_model  # type: ignore[import-untyped]

                model = load_model(str(p))
                logger.info("Loaded Keras model from %s", p)
                return model
            except ImportError:
                logger.error("TensorFlow is required to load Keras models")
                raise
        else:
            model = joblib.load(p)
            logger.info("Loaded joblib model from %s", p)
            return model

    @staticmethod
    def _load_artifact(path: str, name: str) -> Any:
        """Load a generic joblib artifact (scaler, encoder, etc.).

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"{name.title()} file not found: {p}")
        artifact = joblib.load(p)
        logger.info("Loaded %s from %s", name, p)
        return artifact

    def _predict(self, df: pd.DataFrame) -> tuple:
        """Run prediction and extract the top-class label + confidence.

        Returns:
            ``(predicted_label, confidence)`` tuple.
        """
        try:
            # Keras models → predict returns probabilities
            if hasattr(self.model, "predict_proba"):
                probas = self.model.predict_proba(df)
                idx = int(np.argmax(probas, axis=1)[0])
                confidence = float(probas[0][idx])
                if self.model.classes_ is not None:
                    label = self.model.classes_[idx]
                else:
                    label = idx
                return label, confidence

            # Plain predict (e.g. Keras sequential or pipeline without proba)
            preds = self.model.predict(df)
            if hasattr(preds, "shape") and len(preds.shape) > 1 and preds.shape[1] > 1:
                # Probability matrix from Keras
                idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][idx])
                return idx, confidence

            # Single prediction
            pred = preds[0] if hasattr(preds, "__getitem__") else preds
            return pred, 1.0

        except Exception:
            logger.exception("Prediction failed")
            return "UNKNOWN", 0.0
