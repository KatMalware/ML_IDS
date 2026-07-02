# 🛡️ ML-IDS — Machine Learning Intrusion Detection System

A production-quality, hybrid **Intrusion Detection System (IDS)**. ML-IDS combines **Machine Learning anomaly detection** with an ultra-fast **Signature-based Rule Engine** to detect network intrusions with 99%+ accuracy. Built with a hacker-aesthetic CLI for real-time monitoring and forensic SQLite storage.

---

## ✨ Key Features

1. **Hybrid Detection Engine (Next-Gen Architecture)**
   - **Signature Engine:** JSON-based rules (e.g., Nmap SYN Stealth Scans, ACK Scans, Ping Sweeps) catch known threats instantly with 100% precision, bypassing the ML model for speed.
   - **ML Engine:** Uses a pre-trained LightGBM ensemble model to detect complex anomalies and zero-day attack patterns (DoS, PortScans, Brute Force).
2. **Real-time Flow Aggregation**
   - Automatically sniffs packets (`scapy`) and groups them into stateful Network Flows on the fly.
   - Computes 80+ statistical features (flow duration, flag counts, packet lengths) mimicking the CICIDS2017 standard.
3. **Forensic Storage (SQLite)**
   - Automatically logs all threat details (timestamps, IP addresses, ports, severity, confidence, attack type) into `logs/alerts.db` for easy SQL querying and post-attack forensics.
4. **Instant Alerting System**
   - Integrated desktop notifications (`notify-send` for Linux) provide instant pop-up alerts on critical threats, even when running in the background.
5. **Hacker-Aesthetic CLI Dashboard**
   - A clean, color-coded terminal interface displaying real-time packet counts, flow aggregation stats, and critical threat alerts.

---

## 🏗️ Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                    ML-IDS Architecture                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │ Live     │───▶│ Flow         │───▶│ Signature Rule   │   │
│  │ Capture  │    │ Aggregator   │    │ Engine (Fast Path│   │
│  └──────────┘    └──────────────┘    └────────┬─────────┘   │
│    (Scapy)             │                      │             │
│                        ▼                      ▼             │
│                  ┌──────────────┐    ┌──────────────────┐   │
│                  │ LightGBM     │───▶│ Storage Unit     │   │
│                  │ ML Engine    │    │ (SQLite DB)      │   │
│                  └──────────────┘    └────────┬─────────┘   │
│                                               │             │
│                                               ▼             │
│                                      ┌──────────────────┐   │
│                                      │ Alerting Manager │   │
│                                      │ (Desktop Popups) │   │
│                                      └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- `scapy`, `pandas`, `lightgbm`, `scikit-learn`
- Root/Sudo access (required for packet sniffing)

### 2. Live Detection
Start the IDS on your desired network interface (e.g., `wlp0s20f3` for Wi-Fi, or `lo` for loopback testing):

```bash
sudo python detect.py --interface lo --model models/best_model_lightgbm --scaler models/scaler.joblib
```

### 3. Simulating an Attack
To test the Signature Engine and ML Model, run an Nmap scan from another terminal:
```bash
# Triggers the Signature Engine
sudo nmap -sS -p 1-1000 127.0.0.1

# Triggers the ML Anomaly Engine
sudo nmap -sT -p 1-1000 127.0.0.1
```

Watch the terminal for real-time alerts and check your desktop for notifications!

---

## 🛠️ Project Structure
- `detect.py` — Main entry point for the real-time CLI monitor.
- `src/rule_engine.py` — Evaluates flows against `rules/signatures.json`.
- `src/classifier.py` — Orchestrates ML inference and Rule Engine.
- `src/live_capture.py` — Sniffs and aggregates network flows.
- `src/storage.py` — Handles SQLite `alerts.db` storage.
- `src/alerting.py` — Manages desktop notifications.

---

*Built for Security Researchers and Network Defenders.* 🛡️
