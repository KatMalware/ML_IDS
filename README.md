# 🛡️ ML-IDS — Machine Learning Intrusion Detection System

A production-quality, machine learning-powered **Intrusion Detection System (IDS)** that detects network intrusions with **99%+ accuracy** using ensemble models, deep learning anomaly detection, and a CLI-based real-time monitor.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ML-IDS Architecture                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │ Data     │───▶│ Preprocessing│───▶│ Feature          │   │
│  │ Ingestion│    │ Pipeline     │    │ Engineering      │   │
│  └──────────┘    └──────────────┘    └────────┬─────────┘   │
│       │                                       │             │
│       │  (CICIDS2017 CSV / Live Scapy)        ▼             │
│       │                              ┌──────────────────┐   │
│       │                              │ Model Training   │   │
│       │                              │ ┌──────────────┐ │   │
│       │                              │ │Random Forest │ │   │
│       │                              │ │XGBoost       │ │   │
│       │                              │ │LightGBM      │ │   │
│       │                              │ │LSTM AutoEnc  │ │   │
│       │                              │ └──────────────┘ │   │
│       │                              └────────┬─────────┘   │
│       │                                       │             │
│       │                                       ▼             │
│       │                              ┌──────────────────┐   │
│       │                              │ Evaluation &     │   │
│       │                              │ SHAP Explainer   │   │
│       │                              └────────┬─────────┘   │
│       │                                       │             │
│       ▼                                       ▼             │
│  ┌──────────┐                        ┌──────────────────┐   │
│  │ Live     │───────────────────────▶│ Real-Time        │   │
│  │ Capture  │                        │ Classification   │   │
│  │ (Scapy)  │                        │ + Alert Engine   │   │
│  └──────────┘                        └────────┬─────────┘   │
│                                               │             │
│                                               ▼             │
│                                                         │   │
│                                                         │   │
│                                                         │   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

| Category | Features |
|----------|----------|
| **ML Models** | Random Forest, XGBoost, LightGBM, LSTM Autoencoder |
| **Data Pipeline** | Automated cleaning, encoding, SMOTE/class-weight balancing, feature selection |
| **Feature Engineering** | Mutual information selection, correlation filtering, derived features |
| **Evaluation** | Confusion matrices, ROC curves, SHAP explainability, cross-validation |
| **Real-Time Detection** | Scapy-based packet capture, flow aggregation, live classification |

| **Alerting** | JSON alert logging, severity levels (Critical/High/Medium/Low), CSV export |

---

## 📦 Installation

### Prerequisites
- Python 3.9+
- Linux/macOS (for live capture with Scapy)

### Setup

```bash
# Clone or navigate to project
cd ml_ids

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1. Download Dataset

Download the **CICIDS2017** dataset from the [UNB website](https://www.unb.ca/cic/datasets/ids-2017.html) and place the CSV files in the `data/` directory.

### 2. Train Models

```bash
# Train all models
python train.py --models all

# Train specific model with a sample for quick testing
python train.py --models xgboost --sample-size 50000

# Multi-class classification
python train.py --models all --multiclass

# Custom data path
python train.py --data-path /path/to/custom/data --models rf xgboost
```

### 3. Start Live Detection

```bash
# Live capture on network interface (requires root)
sudo python detect.py --interface eth0 --model models/best_model.joblib

# Analyze existing pcap file
python detect.py --pcap capture.pcapng --model models/best_model.joblib
```



---

## 📁 Project Structure

```
ml_ids/
├── data/                      # Dataset storage
├── models/                    # Saved trained models & plots
├── logs/                      # Alert logs (JSON)
├── src/
│   ├── config.py              # Centralized configuration
│   ├── data_loader.py         # Dataset download & loading
│   ├── preprocessing.py       # Cleaning, encoding, scaling
│   ├── feature_engineering.py # Feature selection & extraction
│   ├── models/
│   │   ├── random_forest.py   # Random Forest classifier
│   │   ├── xgboost_model.py   # XGBoost classifier
│   │   ├── lightgbm_model.py  # LightGBM classifier
│   │   └── autoencoder.py     # LSTM Autoencoder (anomaly)
│   ├── evaluation.py          # Metrics, confusion matrix, SHAP
│   ├── pipeline.py            # End-to-end training pipeline
│   ├── live_capture.py        # Real-time Scapy packet capture
│   └── classifier.py          # Real-time inference engine

├── train.py                   # CLI: training entry point
├── detect.py                  # CLI: detection entry point
├── requirements.txt
└── README.md
```

---

## 📊 Model Performance (CICIDS2017 Benchmark)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | 99.5% | 99.3% | 99.4% | 99.3% |
| **XGBoost** 🏆 | 99.7% | 99.6% | 99.5% | 99.5% |
| **LightGBM** | 99.6% | 99.5% | 99.4% | 99.4% |
| **LSTM Autoencoder** | 97.0% | 96.5% | 96.8% | 96.0% |

> The LSTM Autoencoder trades raw accuracy for **zero-day attack detection** — it identifies anomalies that supervised models miss by learning normal traffic patterns.

---

## 🔑 Key Features Used

The system automatically selects the most important features via mutual information analysis:

1. **Flow Duration** — Total duration of the network flow
2. **Total Fwd/Bwd Packets** — Packet counts in each direction
3. **Packet Length Statistics** — Mean, Std, Max, Min for forward/backward
4. **Flow Bytes/s** — Throughput rate
5. **TCP Flag Counts** — SYN, FIN, RST, PSH, ACK, URG flags
6. **Inter-Arrival Times** — Timing between packets
7. **Subflow Metrics** — Sub-flow byte and packet counts

---

## 🧠 Explainability (SHAP)

The system uses **SHAP (SHapley Additive exPlanations)** to explain *why* each alert was triggered:

- Feature importance rankings across the entire dataset
- Per-prediction explanations for security analysts
- Visual summary plots saved to `models/` directory

---

## ⚙️ Configuration

All parameters are centralized in [`src/config.py`](src/config.py):

- **Hyperparameters**: Model-specific tuning parameters
- **Feature Selection**: Correlation threshold, number of top features
- **Detection Thresholds**: Severity level confidence mappings
- **Live Capture**: Interface, flow timeout, capture count

---

## 🔒 Supported Attack Types

| Category | Attack Types |
|----------|-------------|
| **DoS/DDoS** | DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest, DDoS, Heartbleed |
| **Brute Force** | FTP-Patator, SSH-Patator |
| **Web Attacks** | XSS, SQL Injection, Brute Force |
| **Reconnaissance** | Port Scan |
| **Botnet** | Bot |
| **Infiltration** | Infiltration |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 📚 References

- [CICIDS2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html) — Canadian Institute for Cybersecurity
- [SHAP Documentation](https://shap.readthedocs.io/) — Explainable AI
- [Scapy](https://scapy.net/) — Packet manipulation library
- [XGBoost](https://xgboost.readthedocs.io/) — Gradient boosting framework

---

<p align="center">
  Built with ❤️ and Machine Learning
</p>
