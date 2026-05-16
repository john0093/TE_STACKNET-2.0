# ============================================================
# TE-STACKNET 2.0
# File: 00_generate_sample_data.py
# Purpose: Generate a small sample dataset so you can run and
#          test the full pipeline WITHOUT the real Edge-IIoTset.
#          When you get the real dataset, just place the CSVs
#          in the data/ folder and skip this file.
# Run: python 00_generate_sample_data.py
# ============================================================

import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

print("=" * 55)
print("  TE-STACKNET 2.0 — Sample Data Generator")
print("=" * 55)

np.random.seed(42)

NUM_SAMPLES = 20000   # Total rows to generate

# Attack types found in Edge-IIoTset
ATTACK_TYPES = [
    "Normal",
    "DDoS_UDP",
    "DDoS_ICMP",
    "DDoS_TCP",
    "DDoS_HTTP",
    "DoS_SYN",
    "Mirai_Botnet",
    "MITM",
    "SQL_Injection",
    "XSS"
]

# Class distribution (Normal traffic = majority, attacks = minority)
CLASS_WEIGHTS = [0.40, 0.10, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05, 0.04, 0.04]

labels = np.random.choice(ATTACK_TYPES, size=NUM_SAMPLES, p=CLASS_WEIGHTS)

def make_features(label):
    """Generate realistic-looking network features per attack type."""
    base = {
        "frame.len":             np.random.randint(60, 1500),
        "frame.cap_len":         np.random.randint(60, 1500),
        "ip.hdr_len":            np.random.choice([20, 24, 28]),
        "ip.len":                np.random.randint(40, 1480),
        "ip.ttl":                np.random.randint(32, 128),
        "ip.proto":              np.random.choice([6, 17, 1]),   # TCP/UDP/ICMP
        "tcp.srcport":           np.random.randint(1024, 65535),
        "tcp.dstport":           np.random.choice([80, 443, 22, 53, 8080]),
        "tcp.len":               np.random.randint(0, 1400),
        "tcp.ack":               np.random.randint(0, 1),
        "tcp.flags.syn":         0,
        "tcp.flags.fin":         0,
        "tcp.flags.rst":         0,
        "tcp.window_size_value": np.random.randint(1024, 65535),
        "udp.srcport":           np.random.randint(1024, 65535),
        "udp.dstport":           np.random.choice([53, 123, 5353]),
        "udp.length":            np.random.randint(8, 512),
        "icmp.type":             0,
        "flow.duration":         np.random.exponential(1000),
        "flow.pkts_per_sec":     np.random.exponential(50),
        "flow.bytes_per_sec":    np.random.exponential(5000),
        "fwd.pkts":              np.random.randint(1, 200),
        "bwd.pkts":              np.random.randint(0, 100),
        "fwd.bytes":             np.random.randint(40, 50000),
        "bwd.bytes":             np.random.randint(0, 20000),
        "pkt.len.mean":          np.random.randint(40, 1500),
        "pkt.len.std":           np.random.uniform(0, 500),
        "pkt.len.max":           np.random.randint(40, 1500),
        "pkt.len.min":           np.random.randint(20, 100),
        "iat.mean":              np.random.exponential(0.1),
        "iat.std":               np.random.uniform(0, 0.5),
        "iat.max":               np.random.exponential(1),
        "iat.min":               np.random.uniform(0, 0.01),
        "active.mean":           np.random.exponential(0.5),
        "idle.mean":             np.random.exponential(2),
    }

    # Adjust features per attack type to make them distinguishable
    if "DDoS_UDP" in label:
        base["udp.length"] = np.random.randint(500, 1400)
        base["flow.pkts_per_sec"] = np.random.uniform(5000, 50000)
        base["ip.proto"] = 17
    elif "DDoS_ICMP" in label:
        base["icmp.type"] = 8
        base["flow.pkts_per_sec"] = np.random.uniform(3000, 30000)
        base["ip.proto"] = 1
    elif "DDoS_TCP" in label:
        base["tcp.flags.syn"] = 1
        base["flow.pkts_per_sec"] = np.random.uniform(2000, 20000)
        base["ip.proto"] = 6
    elif "DDoS_HTTP" in label:
        base["tcp.dstport"] = 80
        base["tcp.len"] = np.random.randint(200, 1400)
        base["flow.bytes_per_sec"] = np.random.uniform(10000, 100000)
    elif "DoS_SYN" in label:
        base["tcp.flags.syn"] = 1
        base["tcp.flags.ack"] = 0
        base["fwd.pkts"] = np.random.randint(500, 5000)
    elif "Mirai" in label:
        base["tcp.dstport"] = np.random.choice([23, 2323, 22])
        base["fwd.pkts"] = np.random.randint(5, 20)
    elif "MITM" in label:
        base["iat.mean"] = np.random.uniform(0.5, 3)
    elif "SQL" in label:
        base["tcp.dstport"] = np.random.choice([3306, 1433, 5432])
        base["tcp.len"] = np.random.randint(100, 400)
    elif "XSS" in label:
        base["tcp.dstport"] = 80
        base["tcp.len"] = np.random.randint(200, 600)

    return base

print(f"\nGenerating {NUM_SAMPLES:,} samples...")
rows = [make_features(l) for l in labels]

df = pd.DataFrame(rows)
df["Attack_label"] = labels

# Add a binary label column (0=Normal, 1=Attack)
df["Attack_type"] = (df["Attack_label"] != "Normal").astype(int)

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
output_path = "data/edge_iiot_sample.csv"
df.to_csv(output_path, index=False)

print(f"\n✓ Sample dataset saved to: {output_path}")
print(f"  Total rows:   {len(df):,}")
print(f"  Total columns: {df.shape[1]}")
print(f"\n  Class distribution:")
for cls, cnt in df["Attack_label"].value_counts().items():
    pct = cnt / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"    {cls:<20} {cnt:>5}  ({pct:5.1f}%)  {bar}")

print("\n  Next step → Run: python 01_preprocess.py")