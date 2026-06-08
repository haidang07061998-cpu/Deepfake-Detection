import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

WORKING = "/kaggle/working"
OUTPUT_DIR = f"{WORKING}/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === DATASET PATHS (Kaggle datasets) ===
BASE = "/kaggle/input"
DS1_TEST_REAL = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/test/real"
DS1_TEST_FAKE = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/test/fake"
DS2_TEST_REAL = f"{BASE}/birdy654/cifake-real-and-ai-generated-synthetic-images/test/REAL"
DS2_TEST_FAKE = f"{BASE}/birdy654/cifake-real-and-ai-generated-synthetic-images/test/FAKE"

# === MODEL PATHS (upload models as Kaggle dataset) ===
MODEL_DIR = f"{BASE}/deepfake-models"
CNN_PATH = f"{MODEL_DIR}/cnn_baseline.keras"
EFF_PATH = f"{MODEL_DIR}/efficientnet_b0.keras"

print("=" * 60)
print("DEEPFAKE DETECTION - EVALUATION ON KAGGLE")
print("=" * 60)

print("\n[1/4] Loading datasets...")
def decode(ip, lb):
    img = tf.io.read_file(ip)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return tf.cast(img, tf.float32) / 255.0, lb

def mkds(rd, fd):
    rf = sorted(glob.glob(os.path.join(rd, "*.jpg")))
    ff = sorted(glob.glob(os.path.join(fd, "*.jpg")))
    all_files = tf.constant(rf + ff, dtype=tf.string)
    all_labels = tf.constant([0] * len(rf) + [1] * len(ff), dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices((all_files, all_labels))
    ds = ds.map(decode, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

test_ds1 = mkds(DS1_TEST_REAL, DS1_TEST_FAKE)
test_ds2 = mkds(DS2_TEST_REAL, DS2_TEST_FAKE)
print(f"  DS1 test: {sum(b[0].shape[0] for b in test_ds1)} images")
print(f"  DS2 test: {sum(b[0].shape[0] for b in test_ds2)} images")

print("\n[2/4] Loading models...")
cnn = keras.models.load_model(CNN_PATH)
eff = keras.models.load_model(EFF_PATH)
print(f"  CNN: {CNN_PATH}")
print(f"  EfficientNet: {EFF_PATH}")

print("\n[3/4] Running evaluation...")
def get_preds(model, ds):
    y_true, y_prob = [], []
    for im, lb in ds:
        p = model.predict(im, verbose=0).flatten()
        y_prob.extend(p)
        y_true.extend(lb.numpy())
    return np.array(y_true), np.array(y_prob)

def eval_and_plot(name, model, ds, thr, output_dir):
    print(f"\n  Evaluating {name}...")
    y_true, y_prob = get_preds(model, ds)
    y_pred = (y_prob >= thr).astype(int)

    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")
    cm_raw = confusion_matrix(y_true, y_pred)

    metrics = {
        "name": name,
        "threshold": thr,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "auc_roc": roc_auc_score(y_true, y_prob),
    }

    # Normalized confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=["REAL", "FAKE"],
                yticklabels=["REAL", "FAKE"])
    plt.title(f"Normalized Confusion Matrix - {name}", fontsize=14)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    save_path = f"{output_dir}/{name}_cm_norm.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {save_path}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {metrics['auc_roc']:.4f}")
    plt.plot([0, 1], [0, 1], "r--", linewidth=1, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}", fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{name}_roc.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"    Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | AUC={metrics['auc_roc']:.4f}")
    print(f"    Confusion matrix (normalized by true):")
    print(f"      REAL: {cm_norm[0,0]:.2f} REAL->REAL, {cm_norm[0,1]:.2f} REAL->FAKE")
    print(f"      FAKE: {cm_norm[1,0]:.2f} FAKE->REAL, {cm_norm[1,1]:.2f} FAKE->FAKE")
    print(f"    Raw counts: TN={cm_raw[0,0]} FP={cm_raw[0,1]} FN={cm_raw[1,0]} TP={cm_raw[1,1]}")

    return metrics

THRESHOLD = 0.5  # default; adjust if needed
all_results = []
for name, model, ds in [
    ("CNN_DS1", cnn, test_ds1),
    ("EfficientNet_DS1", eff, test_ds1),
    ("EfficientNet_DS2_Cross", eff, test_ds2),
]:
    m = eval_and_plot(name, model, ds, THRESHOLD, OUTPUT_DIR)
    all_results.append(m)

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"{'Model':<28}{'Threshold':<10}{'Acc':<8}{'Prec':<8}{'Rec':<8}{'F1':<8}{'AUC':<8}")
print("-" * 80)
for r in all_results:
    print(f"{r['name']:<28}{r['threshold']:<10.4f}{r['accuracy']:<8.4f}{r['precision']:<8.4f}{r['recall']:<8.4f}{r['f1_score']:<8.4f}{r['auc_roc']:<8.4f}")
print("=" * 80)

pd.DataFrame(all_results).to_csv(f"{OUTPUT_DIR}/results.csv", index=False, encoding="utf-8-sig")

# Comparison bar chart
metrics_names = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
labels_display = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
colors = ["#3498db", "#2ecc71", "#e74c3c"]
fig, ax = plt.subplots(figsize=(12, 6))
for i, res in enumerate(all_results):
    vals = [res[m] for m in metrics_names]
    bars = ax.bar(np.arange(len(metrics_names)) + i * 0.25, vals, 0.25, label=res["name"], color=colors[i], alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("Metrics")
ax.set_ylabel("Value")
ax.set_title("Model Performance Comparison")
ax.set_xticks(np.arange(len(metrics_names)) + 0.25)
ax.set_xticklabels(labels_display)
ax.legend(loc="lower right")
ax.set_ylim(0, 1.15)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/comparison_bar_chart.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print("=" * 60)
print("DONE!")
print("=" * 60)
