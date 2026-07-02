#!/usr/bin/env python3
"""Check what ACTUAL attack flows look like in CICIDS2017 and test model on them."""
import pandas as pd
import numpy as np
import joblib

# Load one file with PortScan data
df = pd.read_csv('data/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv', 
                 encoding='latin-1', low_memory=False, nrows=5000)
df.columns = df.columns.str.strip()

# Feature mapping (same as pipeline)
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

cols = list(feature_map.keys()) + ["Label"]
df = df[[c for c in cols if c in df.columns]].rename(columns=feature_map)

# Show attack samples
attacks = df[df["Label"].str.strip() != "BENIGN"]
normals = df[df["Label"].str.strip() == "BENIGN"]
print(f"Total rows: {len(df)}, Attacks: {len(attacks)}, Normal: {len(normals)}")
print(f"\nAttack types: {attacks['Label'].value_counts().to_dict()}")

# Show a few attack feature values
print("\n=== Sample ATTACK flow features ===")
for i, (_, row) in enumerate(attacks.head(3).iterrows()):
    print(f"\n--- Attack sample {i+1} (label: {row['Label']}) ---")
    for feat in feature_map.values():
        print(f"  {feat:30s} = {row[feat]}")

print("\n=== Sample NORMAL flow features ===")
for i, (_, row) in enumerate(normals.head(1).iterrows()):
    print(f"\n--- Normal sample ---")
    for feat in feature_map.values():
        print(f"  {feat:30s} = {row[feat]}")

# Now test model on actual data
model = joblib.load('models/best_model_lightgbm')
scaler = joblib.load('models/scaler.joblib')

feature_cols = list(feature_map.values())
X_attacks = attacks[feature_cols].head(10).replace([np.inf, -np.inf], np.nan).fillna(0)
X_normals = normals[feature_cols].head(10).replace([np.inf, -np.inf], np.nan).fillna(0)

print("\n=== MODEL PREDICTIONS ON REAL DATA ===")

# Scale and predict attacks
X_a_scaled = scaler.transform(X_attacks.values)
pred_a = model.predict(X_a_scaled)
proba_a = model.predict_proba(X_a_scaled)
print(f"\nAttack predictions: {pred_a}")
print(f"Attack correct: {sum(pred_a == 1)}/{len(pred_a)}")

# Scale and predict normals
X_n_scaled = scaler.transform(X_normals.values)
pred_n = model.predict(X_n_scaled)
print(f"\nNormal predictions: {pred_n}")
print(f"Normal correct: {sum(pred_n == 0)}/{len(pred_n)}")
