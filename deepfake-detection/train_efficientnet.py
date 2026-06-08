import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
sys.path.append(".")

from preprocess import (
    get_ds1_datasets, get_dataset_cardinalities,
    IMG_SIZE, BATCH_SIZE, RANDOM_STATE
)


SEED = RANDOM_STATE
tf.random.set_seed(SEED)
np.random.seed(SEED)

MODEL_SAVE_PATH = "models/efficientnet_b0.keras"
OUTPUT_DIR = "outputs"
os.makedirs("models", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_efficientnet_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = keras.Input(shape=input_shape, name="input_layer")

    # QUAN TRONG: EfficientNet ImageNet yeu cau input [-1, 1]
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="imagenet_norm")(inputs)

    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        pooling=None,
    )
    x = backbone(x)
    backbone.trainable = False

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="EfficientNet_B0")
    return model


def plot_training_history(history, save_path_prefix, title_suffix=""):
    epochs_range = range(1, len(history.history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs_range, history.history["loss"], "b-", label="Train Loss")
    ax1.plot(epochs_range, history.history["val_loss"], "r-", label="Val Loss")
    ax1.set_title(f"Loss - {title_suffix}", fontsize=14)
    ax1.set_xlabel("Epochs"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs_range, history.history["accuracy"], "b-", label="Train Acc")
    ax2.plot(epochs_range, history.history["val_accuracy"], "r-", label="Val Acc")
    ax2.set_title(f"Accuracy - {title_suffix}", fontsize=14)
    ax2.set_xlabel("Epochs"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_path_prefix}_history.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Da luu: {save_path_prefix}_history.png")


def main():
    print("=" * 60)
    print("TRAIN EFFICIENTNET-B0 (CORE TIEN)")
    print("=" * 60)

    print("\n[1/6] Load du lieu DS1...")
    train_ds, valid_ds, test_ds = get_ds1_datasets()
    cardinalities = get_dataset_cardinalities(train_ds, valid_ds, test_ds)
    total_train = cardinalities["train"]
    total_val = cardinalities["val"]
    print(f"  Train: {total_train} | Val: {total_val} | Test: {cardinalities['test']}")

    STEPS_PER_EPOCH = total_train // BATCH_SIZE
    VAL_STEPS = total_val // BATCH_SIZE
    print(f"  Steps/epoch: {STEPS_PER_EPOCH} | Val steps: {VAL_STEPS}")

    train_ds = train_ds.repeat()

    print("\n[2/6] Xay dung mo hinh EfficientNet-B0...")
    model = build_efficientnet_model()
    model.summary()

    print("\n" + "=" * 40)
    print("PHA 1: Train head (backbone frozen) - 30 epochs")
    print("=" * 40)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    callbacks_p1 = [
        keras.callbacks.ModelCheckpoint(
            filepath="models/efficientnet_phase1.keras",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1,
        ),
    ]

    history1 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=30,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_steps=VAL_STEPS,
        callbacks=callbacks_p1,
        verbose=1,
    )
    plot_training_history(history1, f"{OUTPUT_DIR}/efficientnet_phase1", "EfficientNet Phase 1")
    p1_val_acc = max(history1.history["val_accuracy"])
    print(f">>> HOAN THANH PHA 1! Val acc cao nhat: {p1_val_acc:.4f}")

    print("\n" + "=" * 40)
    print("PHA 2: Fine-tune ALL backbone layers - 40 epochs")
    print("=" * 40)

    backbone = model.get_layer("efficientnetb0")
    backbone.trainable = True

    TOTAL_EPOCHS_P2 = 40
    INITIAL_LR = 5e-5
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=INITIAL_LR,
        decay_steps=STEPS_PER_EPOCH * TOTAL_EPOCHS_P2,
        alpha=1e-4,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    callbacks_p2 = [
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1,
        ),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=TOTAL_EPOCHS_P2,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_steps=VAL_STEPS,
        callbacks=callbacks_p2,
        verbose=1,
    )
    plot_training_history(history2, f"{OUTPUT_DIR}/efficientnet_phase2", "EfficientNet Phase 2")
    p2_val_acc = max(history2.history["val_accuracy"])
    print(f">>> HOAN THANH PHA 2! Val acc cao nhat: {p2_val_acc:.4f}")

    print("\n[5/6] Dang luu model...")
    model.save(MODEL_SAVE_PATH)
    print(f"Model luu tai: {MODEL_SAVE_PATH}")

    combined_history = {}
    for key in history1.history.keys():
        combined_history[key] = history1.history[key] + history2.history[key]
    np.save(f"{OUTPUT_DIR}/efficientnet_history.npy", combined_history)

    class CombinedHistory:
        pass
    combined = CombinedHistory()
    combined.history = combined_history
    plot_training_history(combined, f"{OUTPUT_DIR}/efficientnet_full", "EfficientNet Full")

    print("\n[6/6] Danh gia tren test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    print("\n" + "=" * 60)
    print("HOAN THANH TRAIN EFFICIENTNET-B0!")
    print("=" * 60)


if __name__ == "__main__":
    main()
