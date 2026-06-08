import tensorflow as tf; from tensorflow import keras; from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
import numpy as np; import os; import glob; import matplotlib.pyplot as plt
import time
import seaborn as sns; import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

# Mixed precision: 1.5-2x nhanh hon tren GPU
keras.mixed_precision.set_global_policy('mixed_float16')

AUTOTUNE = tf.data.AUTOTUNE; IMG_SIZE=224; BATCH_SIZE=32; RANDOM_STATE=42
SEED=RANDOM_STATE; tf.random.set_seed(SEED); np.random.seed(SEED)

# ============================
# LUU VAO /kaggle/working/
# ============================
WORKING = "/kaggle/working"
MODEL_DIR = f"{WORKING}/models"
OUTPUT_DIR = f"{WORKING}/outputs"
os.makedirs(MODEL_DIR, exist_ok=True); os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE = "/kaggle/input/datasets"
R1 = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/train/real"
F1 = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/train/fake"
Vr = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/valid/real"
Vf = f"{BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/valid/fake"
D2r = f"{BASE}/birdy654/cifake-real-and-ai-generated-synthetic-images/test/REAL"
D2f = f"{BASE}/birdy654/cifake-real-and-ai-generated-synthetic-images/test/FAKE"
TestR = R1.replace("train", "test"); TestF = F1.replace("train", "test")

print(f"Working dir: {WORKING}")
print(f"Model dir: {MODEL_DIR}")
print(f"Output dir: {OUTPUT_DIR}")

# ============================
# RESUME: bo qua phase da hoan thanh
# ============================
CNN_SAVED = os.path.exists(f"{MODEL_DIR}/cnn_baseline.keras")
PHASE1_SAVED = os.path.exists(f"{MODEL_DIR}/effnet_phase1.keras")
PHASE2_SAVED = os.path.exists(f"{MODEL_DIR}/efficientnet_b0.keras")
EVAL_SAVED = os.path.exists(f"{OUTPUT_DIR}/results.csv")

print(f"  CNN done: {CNN_SAVED} | Phase1: {PHASE1_SAVED} | Phase2: {PHASE2_SAVED} | Eval: {EVAL_SAVED}")

print("\n[1/7] Load + augment du lieu...")
def decode(ip, lb):
    img = tf.io.read_file(ip)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return tf.cast(img, tf.float32) / 255.0, lb

def aug(img, lb):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.9, 1.1)
    return img, lb

def count_files(rd, fd):
    return len(glob.glob(os.path.join(rd, "*.jpg"))) + len(glob.glob(os.path.join(fd, "*.jpg")))

TRAIN_COUNT = count_files(R1, F1)
VAL_COUNT = count_files(Vr, Vf)
TEST_COUNT = count_files(TestR, TestF)
DS2_COUNT = count_files(D2r, D2f)
STEPS_PER_EPOCH = TRAIN_COUNT // BATCH_SIZE
VAL_STEPS = max(VAL_COUNT // BATCH_SIZE, 1)

print(f"  Train: {TRAIN_COUNT} | Val: {VAL_COUNT} | Test DS1: {TEST_COUNT} | Test DS2: {DS2_COUNT}")
print(f"  Steps/epoch: {STEPS_PER_EPOCH} | Val steps: {VAL_STEPS}")

def mkds(rd, fd, tr=False):
    rf = sorted(glob.glob(os.path.join(rd, "*.jpg")))
    ff = sorted(glob.glob(os.path.join(fd, "*.jpg")))
    all_files = rf + ff
    all_labels = [0]*len(rf) + [1]*len(ff)
    ds = tf.data.Dataset.from_tensor_slices((all_files, all_labels))
    if tr:
        ds = ds.shuffle(50000, seed=RANDOM_STATE).repeat()
    ds = ds.map(decode, num_parallel_calls=AUTOTUNE)
    if tr:
        ds = ds.map(aug, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

tr_ds = mkds(R1, F1, True)
va_ds = mkds(Vr, Vf)
te_ds = mkds(TestR, TestF)
d2_ds = mkds(D2r, D2f)

class TimeHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.start = time.time()
    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.time() - self.start
        remaining = elapsed / (epoch + 1) * (self.params['epochs'] - epoch - 1)
        print(f"  >>> Epoch {epoch+1}/{self.params['epochs']} | elapsed: {elapsed/60:.1f}min | est. remaining: {remaining/60:.1f}min")

# ========== CNN BASELINE ==========
if not CNN_SAVED:
    print("\n[2/7] Train CNN Baseline (20 epochs)...")
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(32, 3, activation="relu", padding="same", kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.Dropout(0.5)(x)
    o = layers.Dense(1, activation="sigmoid", dtype="float32", bias_initializer=keras.initializers.Constant(-0.5))(x)

    cnn = keras.Model(inputs, o, name="CNN_Baseline")
    cnn.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
    h1 = cnn.fit(tr_ds, validation_data=va_ds, epochs=20, steps_per_epoch=STEPS_PER_EPOCH, validation_steps=VAL_STEPS,
        callbacks=[
            keras.callbacks.ModelCheckpoint(f"{MODEL_DIR}/cnn_baseline.keras", monitor="val_accuracy", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
            keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
            TimeHistory(),
        ], verbose=1)
    cnn.save(f"{MODEL_DIR}/cnn_baseline.keras")
    np.save(f"{OUTPUT_DIR}/cnn_history.npy", h1.history)
    print(f">>> HOAN THANH CNN! Model: {MODEL_DIR}/cnn_baseline.keras")
else:
    print(f"\n[2/7] CNN da co san, bo qua...")

# ========== EFFICIENTNET-B0 PHA 1 (FROZEN BACKBONE) ==========
if not PHASE1_SAVED:
    print("\n[3/7] EfficientNet Phase 1 (15 epochs, backbone frozen)...")
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    # QUAN TRONG: chuan hoa [0,1] -> [-1,1]
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="imagenet_norm")(inp)
    bb = EfficientNetB0(include_top=False, weights="imagenet", pooling=None)
    x = bb(x)
    bb.trainable = False
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    o = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    eff = keras.Model(inp, o, name="EfficientNet_B0")
    eff.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    h2a = eff.fit(tr_ds, validation_data=va_ds, epochs=15, steps_per_epoch=STEPS_PER_EPOCH, validation_steps=VAL_STEPS,
        callbacks=[
            keras.callbacks.ModelCheckpoint(f"{MODEL_DIR}/effnet_phase1.keras", monitor="val_accuracy", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
            keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
            TimeHistory(),
        ], verbose=1)
    p1_acc = max(h2a.history["val_accuracy"])
    print(f">>> HOAN THANH PHA 1! Val acc: {p1_acc:.4f}")
else:
    print(f"\n[3/7] Phase 1 da co san, bo qua...")
    eff = keras.models.load_model(f"{MODEL_DIR}/effnet_phase1.keras")

# ========== EFFICIENTNET-B0 PHA 2 (FINE-TUNE ALL) ==========
if not PHASE2_SAVED:
    print("\n[4/7] EfficientNet Phase 2 (25 epochs, fine-tune ALL layers)...")
    # Neu phase1 bi resume thi load lai
    if PHASE1_SAVED and 'eff' not in dir():
        eff = keras.models.load_model(f"{MODEL_DIR}/effnet_phase1.keras")
    bb = eff.get_layer("efficientnetb0")
    bb.trainable = True
    TOTAL_EPOCHS_P2 = 25
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=5e-5,
        decay_steps=STEPS_PER_EPOCH * TOTAL_EPOCHS_P2,
        alpha=1e-4,
    )
    eff.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    h2b = eff.fit(tr_ds, validation_data=va_ds, epochs=TOTAL_EPOCHS_P2, steps_per_epoch=STEPS_PER_EPOCH, validation_steps=VAL_STEPS,
        callbacks=[
            keras.callbacks.ModelCheckpoint(f"{MODEL_DIR}/efficientnet_b0.keras", monitor="val_accuracy", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
            TimeHistory(),
        ], verbose=1)
    eff.save(f"{MODEL_DIR}/efficientnet_b0.keras")
    p2_acc = max(h2b.history["val_accuracy"])
    print(f">>> HOAN THANH PHA 2! Val acc: {p2_acc:.4f}")
else:
    print(f"\n[4/7] Phase 2 da co san, bo qua...")

# ========== EVALUATION ==========
if not EVAL_SAVED:
    print("\n[5/7] Danh gia...")
    cnn = keras.models.load_model(f"{MODEL_DIR}/cnn_baseline.keras")
    eff = keras.models.load_model(f"{MODEL_DIR}/efficientnet_b0.keras")

    def find_best_threshold(model, val_ds):
        y_t, y_pp = [], []
        for im, lb in val_ds:
            p = model.predict(im, verbose=0).flatten()
            y_pp.extend(p); y_t.extend(lb.numpy())
        y_t = np.array(y_t); y_pp = np.array(y_pp)
        fpr, tpr, thresholds = roc_curve(y_t, y_pp)
        return thresholds[np.argmax(tpr - fpr)]

    print("  Tim nguong toi uu tu validation set...")
    best_thr_cnn = find_best_threshold(cnn, va_ds)
    best_thr_eff = find_best_threshold(eff, va_ds)
    print(f"  Nguong CNN: {best_thr_cnn:.4f} | Nguong EffNet: {best_thr_eff:.4f}")

    results = []
    models_info = [
        ("CNN DS1", cnn, te_ds, best_thr_cnn),
        ("EfficientNet DS1", eff, te_ds, best_thr_eff),
        ("EfficientNet DS2 (Cross)", eff, d2_ds, best_thr_eff),
    ]

    for name, model, ds, thr in models_info:
        print(f"  Dang danh gia {name}...")
        y_t, y_p, y_pp = [], [], []
        for im, lb in ds:
            p = model.predict(im, verbose=0).flatten()
            y_pp.extend(p); y_t.extend(lb.numpy())
        y_t = np.array(y_t); y_pp = np.array(y_pp)
        y_p = (y_pp >= thr).astype(int)

        r = {
            "name": name,
            "threshold": float(thr),
            "accuracy": float(accuracy_score(y_t, y_p)),
            "precision": float(precision_score(y_t, y_p, zero_division=0)),
            "recall": float(recall_score(y_t, y_p)),
            "f1_score": float(f1_score(y_t, y_p)),
            "auc_roc": float(roc_auc_score(y_t, y_pp)),
        }
        results.append(r)
        cm = confusion_matrix(y_t, y_p)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["REAL","FAKE"], yticklabels=["REAL","FAKE"])
        plt.title(f"Confusion Matrix - {name} (thr={thr:.3f})"); plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/{name.replace(' ','_').replace('(','').replace(')','')}_cm.png", dpi=150); plt.close()
        fpr, tpr, _ = roc_curve(y_t, y_pp)
        plt.figure(figsize=(7,6))
        plt.plot(fpr, tpr, label=f"AUC={r['auc_roc']:.4f}"); plt.plot([0,1],[0,1],"r--"); plt.legend()
        plt.title(f"ROC - {name}"); plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/{name.replace(' ','_').replace('(','').replace(')','')}_roc.png", dpi=150); plt.close()
        print(f"    Acc={r['accuracy']:.4f} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f} | F1={r['f1_score']:.4f} | AUC={r['auc_roc']:.4f}")

    print("\n[6/7] Tong hop...")
    print(f"\n{'='*80}")
    print(f"BANG SO SANH TONG HOP (nguong toi uu tu validation)")
    print(f"{'='*80}")
    print(f"{'Model':<28}{'Threshold':<10}{'Acc':<8}{'Prec':<8}{'Rec':<8}{'F1':<8}{'AUC':<8}")
    print(f"{'-'*80}")
    for r in results:
        print(f"{r['name']:<28}{r['threshold']:<10.4f}{r['accuracy']:<8.4f}{r['precision']:<8.4f}{r['recall']:<8.4f}{r['f1_score']:<8.4f}{r['auc_roc']:<8.4f}")
    print(f"{'='*80}")
    pd.DataFrame(results).to_csv(f"{OUTPUT_DIR}/results.csv", index=False)

    print("\n[7/7] Ve bieu do so sanh...")
    metrics_names=["accuracy","precision","recall","f1_score","auc_roc"]
    labels_display=["Accuracy","Precision","Recall","F1-Score","AUC-ROC"]
    colors=["#3498db","#2ecc71","#e74c3c"]
    fig, ax = plt.subplots(figsize=(12,6))
    for i, res in enumerate(results):
        vals = [res[m] for m in metrics_names]
        bars = ax.bar(np.arange(len(metrics_names))+i*0.25, vals, 0.25, label=res["name"], color=colors[i], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Metrics"); ax.set_ylabel("Gia tri")
    ax.set_title("So sanh hieu nang cac mo hinh (threshold toi uu)")
    ax.set_xticks(np.arange(len(metrics_names))+0.25); ax.set_xticklabels(labels_display)
    ax.legend(loc="lower right"); ax.set_ylim(0, 1.15); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}/comparison_bar_chart.png", dpi=150); plt.close()
else:
    print(f"\n[5/7] Evaluation da co san, bo qua...")

print(f"\n{'='*60}")
print("HOAN THANH!")
print(f"Tat ca file nam trong: {WORKING}/")
print(f"  Models: {MODEL_DIR}/")
print(f"  Outputs: {OUTPUT_DIR}/")
print("Vao tab Data ben phai -> Download tung file .keras, .csv, .png")
print("="*60)

print("\n--- Kiem tra file output ---")
for root, dirs, files in os.walk(WORKING):
    for f in files:
        size_mb = os.path.getsize(os.path.join(root, f)) / (1024*1024)
        print(f"  {os.path.join(root, f)}: {size_mb:.2f} MB")
