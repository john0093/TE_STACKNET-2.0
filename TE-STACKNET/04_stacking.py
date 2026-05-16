# ============================================================
# TE-STACKNET 2.0
# File: 04_stacking.py  (FIXED — removed deprecated multi_class arg)
# Purpose: Combine MLP/Transformer + Random Forest predictions
#          using a Logistic Regression meta-classifier.
# Run: python 04_stacking.py
# ============================================================

import numpy as np
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

OUTPUT_FOLDER = "outputs/"
MODEL_FOLDER  = "models/"
os.makedirs(MODEL_FOLDER, exist_ok=True)

print("=" * 55)
print("  TE-STACKNET 2.0 — Step 4: Stacking Meta-Classifier")
print("=" * 55)

# ── Load all prediction probabilities ────────────────────────
print("\n[1/4] Loading model predictions...")

required_files = [
    "transformer_train_probs.npy",
    "transformer_test_probs.npy",
    "rf_train_probs.npy",
    "rf_test_probs.npy",
    "y_train.npy",
    "y_test.npy"
]

for f in required_files:
    if not os.path.exists(os.path.join(OUTPUT_FOLDER, f)):
        print(f"\n  ERROR: '{f}' not found in outputs/")
        print("  → Make sure you ran steps 01, 02, and 03 first.")
        exit(1)

tf_train = np.load(os.path.join(OUTPUT_FOLDER, "transformer_train_probs.npy"))
tf_test  = np.load(os.path.join(OUTPUT_FOLDER, "transformer_test_probs.npy"))
rf_train = np.load(os.path.join(OUTPUT_FOLDER, "rf_train_probs.npy"))
rf_test  = np.load(os.path.join(OUTPUT_FOLDER, "rf_test_probs.npy"))
y_train  = np.load(os.path.join(OUTPUT_FOLDER, "y_train.npy"))
y_test   = np.load(os.path.join(OUTPUT_FOLDER, "y_test.npy"))

print(f"  MLP/Transformer train probs : {tf_train.shape}")
print(f"  Random Forest   train probs : {rf_train.shape}")

# ── Stack predictions ─────────────────────────────────────────
print("\n[2/4] Stacking predictions into meta-features...")

# Make sure both have same number of class columns
min_classes = min(tf_train.shape[1], rf_train.shape[1])
tf_train = tf_train[:, :min_classes]
tf_test  = tf_test[:,  :min_classes]
rf_train = rf_train[:, :min_classes]
rf_test  = rf_test[:,  :min_classes]

# Concatenate: [MLP_probs | RF_probs] per sample
meta_X_train = np.hstack([tf_train, rf_train])
meta_X_test  = np.hstack([tf_test,  rf_test])

print(f"  Meta-feature train shape : {meta_X_train.shape}")
print(f"  Meta-feature test shape  : {meta_X_test.shape}")

# ── Train meta-classifier ─────────────────────────────────────
print("\n[3/4] Training Logistic Regression meta-classifier...")

# NOTE: 'multi_class' argument was removed in scikit-learn >= 1.5
# The solver 'lbfgs' handles multi-class automatically now
meta_clf = LogisticRegression(
    max_iter=1000,
    C=1.0,
    class_weight="balanced",
    solver="lbfgs",
    random_state=42,
    n_jobs=-1
)

meta_clf.fit(meta_X_train, y_train)
print("  Training complete.")

# ── Evaluate ─────────────────────────────────────────────────
print("\n[4/4] Evaluating TE-STACKNET 2.0...")

y_pred       = meta_clf.predict(meta_X_test)
y_pred_proba = meta_clf.predict_proba(meta_X_test)
test_acc     = accuracy_score(y_test, y_pred)

# Load label names for readable report
classes_path = os.path.join(OUTPUT_FOLDER, "label_classes.npy")
label_names  = list(np.load(classes_path, allow_pickle=True)) if os.path.exists(classes_path) else None

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_names))

# ── Individual model accuracies for comparison graph ─────────
tf_preds = np.argmax(tf_test, axis=1)
rf_preds = np.argmax(rf_test, axis=1)

tf_acc = accuracy_score(y_test, tf_preds)
rf_acc = accuracy_score(y_test, rf_preds)

print(f"  Model Accuracy Comparison:")
print(f"    MLP / Transformer alone   : {tf_acc * 100:.2f}%")
print(f"    Random Forest alone       : {rf_acc * 100:.2f}%")
print(f"    TE-STACKNET 2.0 (stacked) : {test_acc * 100:.2f}%")

# ── Save everything ───────────────────────────────────────────
np.save(os.path.join(OUTPUT_FOLDER, "y_pred.npy"),       y_pred)
np.save(os.path.join(OUTPUT_FOLDER, "y_pred_proba.npy"), y_pred_proba)

model_accuracies = {
    "MLP (Transformer)": tf_acc,
    "Random Forest":     rf_acc,
    "TE-STACKNET 2.0":   test_acc
}
joblib.dump(model_accuracies, os.path.join(OUTPUT_FOLDER, "model_accuracies.pkl"))

cm = confusion_matrix(y_test, y_pred)
np.save(os.path.join(OUTPUT_FOLDER, "confusion_matrix.npy"), cm)

joblib.dump(meta_clf, os.path.join(MODEL_FOLDER, "meta_classifier.pkl"))

print("\n" + "=" * 55)
print("  ✓ Stacking Complete!")
print("=" * 55)
print(f"  TE-STACKNET 2.0 Accuracy : {test_acc * 100:.2f}%")
print(f"  Model saved              : models/meta_classifier.pkl")
print("\n  Next step → Run: python 05_evaluate.py")