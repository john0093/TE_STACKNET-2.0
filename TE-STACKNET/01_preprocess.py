# ============================================================
# TE-STACKNET 2.0
# File: 01_preprocess.py
# Purpose: Load raw CSV data, clean it, encode labels,
#          normalize features, and save train/test splits.
# Run: python 01_preprocess.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# ── Settings ─────────────────────────────────────────────────
DATA_FOLDER   = "data/"
OUTPUT_FOLDER = "outputs/"
TEST_SIZE     = 0.2
RANDOM_STATE  = 42

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("=" * 55)
print("  TE-STACKNET 2.0 — Step 1: Preprocessing")
print("=" * 55)

# ── 1. Load all CSVs from data/ folder ───────────────────────
print("\n[1/6] Loading dataset...")

all_files = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")])

if not all_files:
    print("\n  ERROR: No CSV files found in the 'data/' folder.")
    print("  → Run '00_generate_sample_data.py' first, OR")
    print("    place your Edge-IIoTset CSV files in the data/ folder.")
    exit(1)

df_list = []
for fname in all_files:
    fpath = os.path.join(DATA_FOLDER, fname)
    temp = pd.read_csv(fpath, low_memory=False)
    df_list.append(temp)
    print(f"  Loaded: {fname}  ({len(temp):,} rows)")

df = pd.concat(df_list, ignore_index=True)
print(f"\n  Total rows loaded: {len(df):,}")
print(f"  Total columns:     {df.shape[1]}")

# ── 2. Find the label column ──────────────────────────────────
print("\n[2/6] Identifying label column...")

LABEL_COL = None
for candidate in ["Attack_label", "Attack_type", "label", "Label", "class", "Class"]:
    if candidate in df.columns:
        LABEL_COL = candidate
        break

if LABEL_COL is None:
    print("  ERROR: Cannot find label column.")
    print("  Available columns:", list(df.columns[:20]))
    exit(1)

print(f"  Found label column: '{LABEL_COL}'")
print(f"  Unique classes ({df[LABEL_COL].nunique()}):", list(df[LABEL_COL].unique()))

# ── 3. Clean the data ─────────────────────────────────────────
print("\n[3/6] Cleaning data...")

before = len(df)
df.drop_duplicates(inplace=True)
print(f"  Removed duplicates: {before - len(df):,} rows")

# Drop columns where more than 50% values are missing
missing_ratio = df.isnull().mean()
cols_high_missing = missing_ratio[missing_ratio > 0.5].index.tolist()
df.drop(columns=cols_high_missing, inplace=True)
print(f"  Dropped high-null columns: {len(cols_high_missing)}")

# Drop IP/MAC address and timestamp columns (not useful as features)
cols_to_drop = [c for c in df.columns if any(
    x in c.lower() for x in ["ip.src", "ip.dst", "eth.src", "eth.dst", "frame.time", "timestamp"]
)]
df.drop(columns=cols_to_drop, inplace=True, errors="ignore")
print(f"  Dropped non-feature columns: {len(cols_to_drop)}")

print(f"  Rows remaining:    {len(df):,}")
print(f"  Columns remaining: {df.shape[1]}")

# ── 4. Encode labels ──────────────────────────────────────────
print("\n[4/6] Encoding labels...")

le = LabelEncoder()
y = le.fit_transform(df[LABEL_COL].astype(str))

print(f"  Label encoding map:")
for cls, idx in zip(le.classes_, le.transform(le.classes_)):
    print(f"    {idx:>2} → {cls}")

# Save encoder so we can decode predictions later
joblib.dump(le, os.path.join(OUTPUT_FOLDER, "label_encoder.pkl"))
np.save(os.path.join(OUTPUT_FOLDER, "label_classes.npy"), le.classes_)

# ── 5. Prepare feature matrix ─────────────────────────────────
print("\n[5/6] Preparing features...")

# Drop the label column and keep only numeric columns
X = df.drop(columns=[LABEL_COL])
X = X.select_dtypes(include=[np.number])

# Replace inf values and fill NaN with 0
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

print(f"  Feature matrix shape: {X.shape}")

# ── 6. Normalize → Split → Save ───────────────────────────────
print("\n[6/6] Normalizing, splitting, and saving...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, "scaler.pkl"))

# Save feature names for reference
np.save(os.path.join(OUTPUT_FOLDER, "feature_names.npy"), np.array(X.columns.tolist()))

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

np.save(os.path.join(OUTPUT_FOLDER, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_FOLDER, "X_test.npy"),  X_test)
np.save(os.path.join(OUTPUT_FOLDER, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_FOLDER, "y_test.npy"),  y_test)

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ✓ Preprocessing Complete!")
print("=" * 55)
print(f"  Training samples : {len(X_train):,}")
print(f"  Testing samples  : {len(X_test):,}")
print(f"  Features         : {X_train.shape[1]}")
print(f"  Classes          : {len(le.classes_)}")
print(f"  Saved to         : {OUTPUT_FOLDER}")
print("\n  Next step → Run: python 02_transformer.py")