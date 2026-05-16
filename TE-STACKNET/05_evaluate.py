# ============================================================
# TE-STACKNET 2.0
# File: 05_evaluate.py
# Purpose: Generate all output graphs:
#   1. Accuracy comparison bar chart
#   2. Precision / Recall / F1 per class
#   3. Confusion matrix heatmap
#   4. Training history (loss & accuracy curves)
# Run: python 05_evaluate.py
# ============================================================

import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# ── Settings ─────────────────────────────────────────────────
OUTPUT_FOLDER = "outputs/"

# Use a clean plot style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})

print("=" * 55)
print("  TE-STACKNET 2.0 — Step 5: Evaluation & Graphs")
print("=" * 55)

# ── Load required outputs ─────────────────────────────────────
print("\n[0/5] Loading saved outputs...")

def load_npy(name):
    path = os.path.join(OUTPUT_FOLDER, name)
    if not os.path.exists(path):
        print(f"  ERROR: '{name}' not found. Run previous steps first.")
        exit(1)
    return np.load(path, allow_pickle=True)

y_test  = load_npy("y_test.npy")
y_pred  = load_npy("y_pred.npy")
cm      = load_npy("confusion_matrix.npy")

label_classes = load_npy("label_classes.npy")
label_names   = list(label_classes)

model_accuracies = joblib.load(os.path.join(OUTPUT_FOLDER, "model_accuracies.pkl"))

# Load transformer training history if available
history_path = os.path.join(OUTPUT_FOLDER, "transformer_history.npy")
history = np.load(history_path, allow_pickle=True).item() if os.path.exists(history_path) else None

# ── Graph 1: Accuracy Comparison Bar Chart ───────────────────
print("\n[1/5] Generating Accuracy Comparison chart...")

fig, ax = plt.subplots(figsize=(8, 5))

models = list(model_accuracies.keys())
accs   = [v * 100 for v in model_accuracies.values()]
colors = ["#4C72B0", "#DD8452", "#55A868"]

bars = ax.bar(models, accs, color=colors, width=0.5, edgecolor="white", linewidth=1.2)

# Add value labels on bars
for bar, acc in zip(bars, accs):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{acc:.2f}%",
        ha="center", va="bottom", fontweight="bold", fontsize=12
    )

ax.set_ylim(0, 115)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison — TE-STACKNET 2.0 vs Baselines")
ax.spines[["top", "right"]].set_visible(False)

# Highlight the best model
best_idx = accs.index(max(accs))
bars[best_idx].set_edgecolor("#222222")
bars[best_idx].set_linewidth(2.5)

ax.text(0.5, 0.95, "★ Best model highlighted with border",
        transform=ax.transAxes, ha="center", fontsize=9, color="gray")

plt.tight_layout()
save_path = os.path.join(OUTPUT_FOLDER, "graph1_accuracy_comparison.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {save_path}")

# ── Graph 2: Precision / Recall / F1 per class ───────────────
print("\n[2/5] Generating Precision/Recall/F1 chart...")

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average=None, labels=range(len(label_names))
)

# Trim label_names if needed
precision = precision[:len(label_names)]
recall    = recall[:len(label_names)]
f1        = f1[:len(label_names)]

x = np.arange(len(label_names))
width = 0.25

fig, ax = plt.subplots(figsize=(max(10, len(label_names) * 1.2), 5))

b1 = ax.bar(x - width, precision * 100, width, label="Precision", color="#4C72B0", alpha=0.85)
b2 = ax.bar(x,         recall    * 100, width, label="Recall",    color="#55A868", alpha=0.85)
b3 = ax.bar(x + width, f1        * 100, width, label="F1-Score",  color="#DD8452", alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(label_names, rotation=35, ha="right", fontsize=9)
ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)")
ax.set_title("Precision, Recall, and F1-Score per Class — TE-STACKNET 2.0")
ax.legend(loc="upper right")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
save_path = os.path.join(OUTPUT_FOLDER, "graph2_precision_recall_f1.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {save_path}")

# ── Graph 3: Confusion Matrix ─────────────────────────────────
print("\n[3/5] Generating Confusion Matrix...")

# Normalize so each row sums to 100%
cm_norm = cm.astype(float)
row_sums = cm_norm.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1   # avoid divide-by-zero
cm_norm = cm_norm / row_sums * 100

fig_size = max(8, len(label_names) * 0.9)
fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    xticklabels=label_names,
    yticklabels=label_names,
    ax=ax,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={"label": "Recall (%)"}
)

ax.set_title("Confusion Matrix (Row-Normalized %) — TE-STACKNET 2.0", pad=14)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label", fontsize=11)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

plt.tight_layout()
save_path = os.path.join(OUTPUT_FOLDER, "graph3_confusion_matrix.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {save_path}")

# ── Graph 4: Training History (Loss & Accuracy) ───────────────
if history:
    print("\n[4/5] Generating Training History chart...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["accuracy"]) + 1)

    # Accuracy
    ax1.plot(epochs, [v*100 for v in history["accuracy"]],
             label="Train", color="#4C72B0", linewidth=2)
    ax1.plot(epochs, [v*100 for v in history["val_accuracy"]],
             label="Validation", color="#DD8452", linewidth=2, linestyle="--")
    ax1.set_title("Transformer — Accuracy per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.legend()
    ax1.spines[["top", "right"]].set_visible(False)

    # Loss
    ax2.plot(epochs, history["loss"],
             label="Train", color="#4C72B0", linewidth=2)
    ax2.plot(epochs, history["val_loss"],
             label="Validation", color="#DD8452", linewidth=2, linestyle="--")
    ax2.set_title("Transformer — Loss per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Temporal Transformer Training History", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_FOLDER, "graph4_training_history.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")
else:
    print("\n[4/5] Skipping training history (transformer_history.npy not found)")

# ── Graph 5: Per-class F1 horizontal bar ─────────────────────
print("\n[5/5] Generating F1-Score summary chart...")

sorted_idx = np.argsort(f1)
sorted_f1  = f1[sorted_idx] * 100
sorted_lbl = [label_names[i] for i in sorted_idx]

cmap   = plt.cm.RdYlGn
colors = [cmap(v / 100) for v in sorted_f1]

fig, ax = plt.subplots(figsize=(8, max(4, len(label_names) * 0.5)))
bars = ax.barh(sorted_lbl, sorted_f1, color=colors, edgecolor="white")

for bar, v in zip(bars, sorted_f1):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"{v:.1f}%", va="center", fontsize=9)

ax.set_xlim(0, 115)
ax.set_xlabel("F1-Score (%)")
ax.set_title("F1-Score per Class — TE-STACKNET 2.0\n(sorted low → high)")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
save_path = os.path.join(OUTPUT_FOLDER, "graph5_f1_per_class.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {save_path}")

# ── Final summary ─────────────────────────────────────────────
overall_acc = accuracy_score(y_test, y_pred) * 100
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="macro"
)

print("\n" + "=" * 55)
print("  ✓ Evaluation Complete! All graphs saved.")
print("=" * 55)
print(f"  Overall Accuracy  : {overall_acc:.2f}%")
print(f"  Macro Precision   : {macro_p * 100:.2f}%")
print(f"  Macro Recall      : {macro_r * 100:.2f}%")
print(f"  Macro F1-Score    : {macro_f1 * 100:.2f}%")
print(f"\n  Graphs saved in   : {OUTPUT_FOLDER}")
print("  graph1_accuracy_comparison.png")
print("  graph2_precision_recall_f1.png")
print("  graph3_confusion_matrix.png")
print("  graph4_training_history.png")
print("  graph5_f1_per_class.png")
print("\n  ★ Your TE-STACKNET 2.0 project is complete!")