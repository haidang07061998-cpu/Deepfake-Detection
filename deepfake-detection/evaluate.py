import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
import pandas as pd
import os
import sys
sys.path.append(".")

from preprocess import (
    get_ds1_datasets, get_ds2_test_dataset,
    get_dataset_cardinalities, BATCH_SIZE
)


OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_trained_model(model_path):
    print(f"Dang load model tu: {model_path}")
    model = keras.models.load_model(model_path)
    print(f"  Loaded: {model.name}")
    return model


def find_best_threshold(model, val_ds):
    y_t, y_pp = [], []
    for im, lb in val_ds:
        p = model.predict(im, verbose=0).flatten()
        y_pp.extend(p); y_t.extend(lb.numpy())
    y_t = np.array(y_t); y_pp = np.array(y_pp)
    fpr, tpr, thresholds = roc_curve(y_t, y_pp)
    return thresholds[np.argmax(tpr - fpr)]


def get_predictions_and_labels(model, dataset):
    all_preds = []
    all_labels = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    y_pred_proba = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_labels).flatten()
    return y_true, y_pred_proba


def compute_metrics(y_true, y_pred_proba, threshold):
    y_pred = (y_pred_proba >= threshold).astype(np.int32)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        metrics["auc_roc"] = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        metrics["auc_roc"] = 0.0
    return metrics, y_pred


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=["REAL", "FAKE"],
                yticklabels=["REAL", "FAKE"])
    plt.title(title, fontsize=14)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Da luu: {save_path}")

    cm_raw = confusion_matrix(y_true, y_pred)
    print(f"  Raw counts:\n    TN={cm_raw[0,0]} FP={cm_raw[0,1]}\n    FN={cm_raw[1,0]} TP={cm_raw[1,1]}")
    print(f"  Normalized (by true):\n    REAL: {cm[0,0]:.2%} REAL->REAL, {cm[0,1]:.2%} REAL->FAKE\n    FAKE: {cm[1,0]:.2%} FAKE->REAL, {cm[1,1]:.2%} FAKE->FAKE")


def plot_roc_curve(y_true, y_pred_proba, model_name, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc_val = roc_auc_score(y_true, y_pred_proba)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {auc_val:.4f}")
    plt.plot([0, 1], [0, 1], "r--", linewidth=1, label="Random")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}", fontsize=14)
    plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Da luu: {save_path}")


def save_results_to_csv(results_list, filepath):
    df = pd.DataFrame(results_list)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"Da luu ket qua: {filepath}")


def plot_comparison_bar_chart(results_list, save_path):
    metrics_names = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics_names))
    width = 0.25
    for i, res in enumerate(results_list):
        values = [res[m] for m in metrics_names]
        bars = ax.bar(x + i * width, values, width, label=res["name"], color=colors[i], alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Metrics"); ax.set_ylabel("Gia tri")
    ax.set_title("So sanh hieu nang cac mo hinh (threshold toi uu)", fontsize=14)
    ax.set_xticks(x + width); ax.set_xticklabels(labels)
    ax.legend(loc="lower right"); ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Da luu: {save_path}")


def main():
    print("=" * 60)
    print("DANH GIA MO HINH DEEPFAKE DETECTION")
    print("=" * 60)

    print("\n[1/6] Load du lieu...")
    _, valid_ds, test_ds_ds1 = get_ds1_datasets()
    ds2_test = get_ds2_test_dataset()
    print(f"  DS1 Val: {get_dataset_cardinalities(None, valid_ds, None)['val']} | DS1 Test: {get_dataset_cardinalities(None, None, test_ds_ds1)['test']}")
    ds2_count = sum(batch[0].shape[0] for batch in ds2_test)
    print(f"  DS2 Test: {ds2_count}")

    print("\n[2/6] Load mo hinh...")
    cnn_model = load_trained_model("models/cnn_baseline (1).keras")
    eff_model = load_trained_model("models/efficientnet_b0 (1).keras")

    print("\n[3/6] Tim nguong toi uu tu validation set...")
    best_thr_cnn = find_best_threshold(cnn_model, valid_ds)
    best_thr_eff = find_best_threshold(eff_model, valid_ds)
    print(f"  CNN threshold: {best_thr_cnn:.4f} | EffNet threshold: {best_thr_eff:.4f}")

    all_results = []
    eval_configs = [
        ("CNN_DS1", cnn_model, test_ds_ds1, best_thr_cnn),
        ("EfficientNet_DS1", eff_model, test_ds_ds1, best_thr_eff),
        ("EfficientNet_DS2_Cross", eff_model, ds2_test, best_thr_eff),
    ]

    for name, model, ds, thr in eval_configs:
        weight = "4/6" if "DS1" in name else "5/6"
        print(f"\n[{weight}] Danh gia {name} (thr={thr:.4f})...")
        y_true, y_proba = get_predictions_and_labels(model, ds)
        metrics, y_pred = compute_metrics(y_true, y_proba, thr)
        metrics["name"] = name
        metrics["threshold"] = float(thr)
        all_results.append(metrics)

        plot_confusion_matrix(y_true, y_pred,
                              f"Confusion Matrix - {name} (thr={thr:.3f})",
                              f"{OUTPUT_DIR}/{name}_cm.png")
        plot_roc_curve(y_true, y_proba, name,
                       f"{OUTPUT_DIR}/{name}_roc.png")
        print(f"  Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | AUC={metrics['auc_roc']:.4f}")

    print("\n[6/6] Tong hop ket qua...")
    print("\n" + "=" * 80)
    print("BANG SO SANH TONG HOP (nguong toi uu tu validation)")
    print("=" * 80)
    print(f"{'Model':<28}{'Threshold':<10}{'Acc':<8}{'Prec':<8}{'Rec':<8}{'F1':<8}{'AUC':<8}")
    print("-" * 80)
    for res in all_results:
        print(f"{res['name']:<28}{res['threshold']:<10.4f}{res['accuracy']:<8.4f}{res['precision']:<8.4f}{res['recall']:<8.4f}{res['f1_score']:<8.4f}{res['auc_roc']:<8.4f}")
    print("=" * 80)

    save_results_to_csv(all_results, f"{OUTPUT_DIR}/results.csv")
    plot_comparison_bar_chart(all_results, f"{OUTPUT_DIR}/comparison_bar_chart.png")

    print("\n" + "=" * 60)
    print("HOAN THANH DANH GIA!")
    print("=" * 60)


if __name__ == "__main__":
    main()
