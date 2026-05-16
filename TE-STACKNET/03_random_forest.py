# ============================================================
# TE-STACKNET 2.0
# File: 03_random_forest.py
# Purpose: Train a Random Forest model on the same data.
#          Its predictions will be combined with the
#          Transformer predictions in the stacking step.
# Run: python 03_random_forest.py
# ============================================================

import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ── Settings ─────────────────────────────────────────────────
OUTPUT_FOLDER = "outputs/"
MODEL_FOLDER  = "models/"

os.makedirs(MODEL_FOLDER, exist_ok=True)

print("=" * 55)
print("  TE-STACKNET 2.0 — Step 3: Random Forest")
print("=" * 55)

# ── Load data ─────────────────────────────────────────────────
print("\n[1/3] Loading preprocessed data...")

def load_data():
    required = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"]
    for f in required:
        if not os.path.exists(os.path.join(OUTPUT_FOLDER, f)):
            print(f"  ERROR: '{f}' not found.")
            print("  → Run: python 01_preprocess.py  first")
            exit(1)

    X_train = np.load(os.path.join(OUTPUT_FOLDER, "X_train.npy"))
    X_test  = np.load(os.path.join(OUTPUT_FOLDER, "X_test.npy"))
    y_train = np.load(os.path.join(OUTPUT_FOLDER, "y_train.npy"))
    y_test  = np.load(os.path.join(OUTPUT_FOLDER, "y_test.npy"))
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = load_data()

print(f"  X_train shape : {X_train.shape}")
print(f"  X_test  shape : {X_test.shape}")

# ── Train Random Forest ───────────────────────────────────────
print("\n[2/3] Training Random Forest (this may take a few minutes)...")
print("  n_estimators=200, max_depth=20, n_jobs=-1 (uses all CPU cores)")

rf = RandomForestClassifier(
    n_estimators=200,        # 200 decision trees
    max_depth=20,            # Limit tree depth to prevent overfitting
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",     # Each split considers sqrt(features) candidates
    class_weight="balanced", # Handle class imbalance automatically
    random_state=42,
    n_jobs=-1,               # Use all available CPU cores
    verbose=1
)

rf.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────
print("\n[3/3] Evaluating and saving...")

y_pred = rf.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

# Load label classes for readable report
classes_path = os.path.join(OUTPUT_FOLDER, "label_classes.npy")
if os.path.exists(classes_path):
    label_names = np.load(classes_path, allow_pickle=True)
else:
    label_names = [str(i) for i in range(len(np.unique(y_test)))]

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_names))

# ── Feature importance ────────────────────────────────────────
feature_names_path = os.path.join(OUTPUT_FOLDER, "feature_names.npy")
if os.path.exists(feature_names_path):
    feature_names = np.load(feature_names_path, allow_pickle=True)
    importances    = rf.feature_importances_
    top_idx        = np.argsort(importances)[::-1][:10]
    print("  Top 10 most important features:")
    for rank, i in enumerate(top_idx, 1):
        print(f"    {rank:>2}. {feature_names[i]:<35} {importances[i]:.4f}")

# ── Save predictions (for stacking) ─────────────────────────
train_probs = rf.predict_proba(X_train)
test_probs  = rf.predict_proba(X_test)

np.save(os.path.join(OUTPUT_FOLDER, "rf_train_probs.npy"), train_probs)
np.save(os.path.join(OUTPUT_FOLDER, "rf_test_probs.npy"),  test_probs)

# Save the trained model
joblib.dump(rf, os.path.join(MODEL_FOLDER, "random_forest.pkl"))

# ── Summary ──────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ✓ Random Forest Training Complete!")
print("=" * 55)
print(f"  Test Accuracy : {test_acc * 100:.2f}%")
print(f"  Model saved   : models/random_forest.pkl")
print("\n  Next step → Run: python 04_stacking.py")