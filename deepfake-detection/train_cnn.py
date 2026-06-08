import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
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

MODEL_SAVE_PATH = "models/cnn_baseline.keras"
OUTPUT_DIR = "outputs"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """Xay dung mo hinh CNN Baseline voi 3 khoi Conv2D + MaxPooling."""
    inputs = keras.Input(shape=input_shape, name="input_layer")

    # Khoi 1: Conv2D 32, kernel 3x3, ReLU, MaxPooling 2x2
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Khoi 2: Conv2D 64, kernel 3x3, ReLU, MaxPooling 2x2
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same",
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Khoi 3: Conv2D 128, kernel 3x3, ReLU, MaxPooling 2x2
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same",
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Phan phan loai
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_Baseline")
    return model


def plot_training_history(history, save_path_prefix):
    """Ve bieu do loss va accuracy trong qua trinh train."""
    epochs_range = range(1, len(history.history["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bieu do Loss
    ax1.plot(epochs_range, history.history["loss"], "b-", label="Train Loss")
    ax1.plot(epochs_range, history.history["val_loss"], "r-", label="Val Loss")
    ax1.set_title("Bieu do Loss - CNN Baseline", fontsize=14)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bieu do Accuracy
    ax2.plot(epochs_range, history.history["accuracy"], "b-", label="Train Acc")
    ax2.plot(epochs_range, history.history["val_accuracy"], "r-", label="Val Acc")
    ax2.set_title("Bieu do Accuracy - CNN Baseline", fontsize=14)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_path_prefix}_history.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Da luu bieu do train: {save_path_prefix}_history.png")


def main():
    """Ham main: load du lieu, xay dung mo hinh, train va luu model."""
    print("=" * 60)
    print("TRAIN MO HINH CNN BASELINE")
    print("=" * 60)

    # 1. Load du lieu
    print("\n[1/5] Dang load du lieu DS1...")
    train_ds, valid_ds, test_ds = get_ds1_datasets()
    cardinalities = get_dataset_cardinalities(train_ds, valid_ds, test_ds)
    print(f"  Train: {cardinalities['train']} mau")
    print(f"  Val:   {cardinalities['val']} mau")
    print(f"  Test:  {cardinalities['test']} mau")

    # 2. Lay mo hinh
    print("\n[2/5] Dang xay dung mo hinh CNN Baseline...")
    strategy = tf.distribute.MirroredStrategy() if len(tf.config.list_physical_devices('GPU')) > 1 else tf.distribute.get_strategy()
    with strategy.scope():
        model = build_cnn_model()
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
    model.summary()

    # 3. Callbacks
    print("\n[3/5] Thiet lap callbacks...")
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # 4. Train mo hinh
    print("\n[4/5] Bat dau train mo hinh...")
    history = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=20,
        callbacks=callbacks,
        verbose=1,
    )

    # 5. Luu model va bieu do
    print("\n[5/5] Luu model va ket qua...")
    model.save(MODEL_SAVE_PATH)
    print(f"Model da duoc luu tai: {MODEL_SAVE_PATH}")

    np.save(f"{OUTPUT_DIR}/cnn_history.npy", history.history)
    plot_training_history(history, f"{OUTPUT_DIR}/cnn")

    # Danh gia nhanh tren test set
    print("\nDanh gia tren test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    print("\n" + "=" * 60)
    print("HOAN THANH TRAIN CNN BASELINE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
