"""
Centralized configuration for the ML-IDS project.
All paths, hyperparameters, feature lists, and thresholds in one place.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
#  Dataset Configuration
# ──────────────────────────────────────────────
DATASET_NAME = "CICIDS2017"

# CICIDS2017 CSV file URLs (hosted on multiple mirrors)
CICIDS2017_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]

# Label column in the dataset
LABEL_COLUMN = " Label"

# Normal traffic label
NORMAL_LABEL = "BENIGN"

# ──────────────────────────────────────────────
#  Attack Categories (CICIDS2017)
# ──────────────────────────────────────────────
ATTACK_CATEGORIES = {
    "BENIGN": "Normal",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "Heartbleed": "DoS",
    "Web Attack \x96 Brute Force": "Web Attack",
    "Web Attack \x96 XSS": "Web Attack",
    "Web Attack \x96 Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
    "Bot": "Botnet",
    "PortScan": "Port Scan",
    "DDoS": "DDoS",
}

# Binary classification mapping
BINARY_LABELS = {
    "BENIGN": 0,  # Normal
    # Everything else → 1 (Attack)
}

# ──────────────────────────────────────────────
#  Feature Configuration
# ──────────────────────────────────────────────
# Features to drop (identifiers, not useful for ML)
DROP_FEATURES = [
    "Flow ID",
    " Source IP",
    " Source Port",
    " Destination IP",
    " Destination Port",
    " Timestamp",
]

# Top features identified by mutual information (updated after training)
TOP_FEATURES = None  # Will be set dynamically during feature selection

# Correlation threshold for dropping redundant features
CORRELATION_THRESHOLD = 0.95

# Number of top features to select
N_TOP_FEATURES = 40

# ──────────────────────────────────────────────
#  Preprocessing
# ──────────────────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42
SAMPLE_SIZE = None  # Set to int to subsample (e.g., 100000 for quick testing)

# Class imbalance handling
USE_SMOTE = False  # SMOTE can be slow on large datasets; use class_weight instead
CLASS_WEIGHT = "balanced"  # Used in tree-based models

# Scaling
SCALER_TYPE = "standard"  # "standard" or "minmax"

# ──────────────────────────────────────────────
#  Model Hyperparameters
# ──────────────────────────────────────────────

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "early_stopping_rounds": 10,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": -1,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

# LSTM Autoencoder (CPU-optimized — lighter architecture for Intel i7)
AUTOENCODER_PARAMS = {
    "encoding_dim": 32,
    "lstm_units": [64, 32],  # Reduced from [128, 64] for CPU
    "dropout_rate": 0.2,
    "epochs": 30,
    "batch_size": 256,
    "validation_split": 0.1,
    "learning_rate": 0.001,
    "threshold_percentile": 95,  # Anomaly threshold
}

# ──────────────────────────────────────────────
#  Evaluation
# ──────────────────────────────────────────────
CV_FOLDS = 5
SHAP_SAMPLE_SIZE = 500  # Number of samples for SHAP (expensive computation)

# ──────────────────────────────────────────────
#  Live Detection
# ──────────────────────────────────────────────
DEFAULT_INTERFACE = "eth0"
FLOW_TIMEOUT = 5  # seconds (reduced for faster real-time alerting on short flows)
CAPTURE_COUNT = 0  # 0 = unlimited
ALERT_LOG_FILE = LOGS_DIR / "alerts.json"

# Alert severity thresholds (based on model confidence)
SEVERITY_THRESHOLDS = {
    "critical": 0.95,
    "high": 0.85,
    "medium": 0.70,
    "low": 0.50,
}

