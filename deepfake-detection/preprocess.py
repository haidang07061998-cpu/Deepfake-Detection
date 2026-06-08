import tensorflow as tf
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from shutil import copy2


AUTOTUNE = tf.data.AUTOTUNE

IMG_SIZE = 224
BATCH_SIZE = 32
RANDOM_STATE = 42

# --- DUONG DAN LOCAL (Windows) ---
DS1_SOURCE_REAL = r"F:\Deepfake\real_vs_fake\real-vs-fake\train\real"
DS1_SOURCE_FAKE = r"F:\Deepfake\real_vs_fake\real-vs-fake\train\fake"
DS1_VALID_REAL = r"F:\Deepfake\real_vs_fake\real-vs-fake\valid\real"
DS1_VALID_FAKE = r"F:\Deepfake\real_vs_fake\real-vs-fake\valid\fake"

DS2_TEST_REAL = r"F:\Deepfake\test\REAL"
DS2_TEST_FAKE = r"F:\Deepfake\test\FAKE"

# --- DUONG DAN KAGGLE (se dung khi bien moi truong KAGGLE_KERNEL_RUN_TYPE ton tai) ---
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    KAGGLE_BASE = "/kaggle/input/datasets"
    DS1_SOURCE_REAL = f"{KAGGLE_BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/train/real"
    DS1_SOURCE_FAKE = f"{KAGGLE_BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/train/fake"
    DS1_VALID_REAL = f"{KAGGLE_BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/valid/real"
    DS1_VALID_FAKE = f"{KAGGLE_BASE}/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/valid/fake"
    DS2_BASE = f"{KAGGLE_BASE}/birdy654/cifake-real-and-ai-generated-synthetic-images"
    DS2_TEST_REAL = f"{DS2_BASE}/test/REAL"
    DS2_TEST_FAKE = f"{DS2_BASE}/test/FAKE"


def prepare_ds1_folder_structure(source_real, source_fake, target_base):
    """Sao chep va chia DS1 thanh train/val/test theo ty le 70/15/15."""
    np.random.seed(RANDOM_STATE)

    real_images = sorted(glob.glob(os.path.join(source_real, "*.jpg")))
    fake_images = sorted(glob.glob(os.path.join(source_fake, "*.jpg")))

    fake_images = fake_images[:len(real_images)]

    real_labels = np.zeros(len(real_images))
    fake_labels = np.ones(len(fake_images))

    X = np.array(real_images + fake_images)
    y = np.concatenate([real_labels, fake_labels])

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )

    train_ratio = 0.7 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=1 - train_ratio,
        random_state=RANDOM_STATE, stratify=y_temp
    )

    mappings = [
        (X_train, y_train, target_base, "train"),
        (X_val, y_val, target_base, "valid"),
        (X_test, y_test, target_base, "test"),
    ]

    for paths, labels, base, split in mappings:
        real_dir = os.path.join(base, split, "real")
        fake_dir = os.path.join(base, split, "fake")
        os.makedirs(real_dir, exist_ok=True)
        os.makedirs(fake_dir, exist_ok=True)

        for src_path, label in zip(paths, labels):
            fname = os.path.basename(src_path)
            dst = os.path.join(real_dir if label == 0 else fake_dir, fname)
            if not os.path.exists(dst):
                try:
                    copy2(src_path, dst)
                except Exception:
                    pass

    print(f"DS1 da duoc chia: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")


def decode_image(image_path, label):
    """Doc va giai ma anh JPEG."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def augment_image(image, label):
    """Data augmentation co ban (dung chung)."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_hue(image, max_delta=0.05)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def augment_image_strong(image, label):
    """Data augmentation manh hon (cho EfficientNet fine-tune)."""
    # Random crop + resize
    crop_size = int(IMG_SIZE * 0.85)
    image = tf.image.random_crop(image, size=[crop_size, crop_size, 3])
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    # Flip
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    # Color
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.75, upper=1.25)
    image = tf.image.random_hue(image, max_delta=0.08)
    image = tf.image.random_saturation(image, lower=0.7, upper=1.3)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def create_dataset_from_dir(real_dir, fake_dir, is_train=False, batch_size=BATCH_SIZE):
    """Tao tf.data.Dataset tu thu muc real va fake (dam bao nhan khong bi lech)."""
    real_files = sorted(glob.glob(os.path.join(real_dir, "*.jpg")))
    fake_files = sorted(glob.glob(os.path.join(fake_dir, "*.jpg")))
    all_files = real_files + fake_files
    all_labels = [0] * len(real_files) + [1] * len(fake_files)

    dataset = tf.data.Dataset.from_tensor_slices((all_files, all_labels))

    if is_train:
        dataset = dataset.shuffle(buffer_size=10000, seed=RANDOM_STATE)

    dataset = dataset.map(decode_image, num_parallel_calls=AUTOTUNE)

    if is_train:
        dataset = dataset.map(augment_image, num_parallel_calls=AUTOTUNE)

    dataset = dataset.batch(batch_size).prefetch(AUTOTUNE)
    return dataset


def create_dataset_from_paths(image_paths, labels, is_train=False, batch_size=BATCH_SIZE):
    """Tao tf.data.Dataset tu danh sach duong dan va nhan."""
    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    dataset = tf.data.Dataset.zip((path_ds, label_ds))

    if is_train:
        dataset = dataset.shuffle(buffer_size=10000, seed=RANDOM_STATE)

    dataset = dataset.map(decode_image, num_parallel_calls=AUTOTUNE)

    if is_train:
        dataset = dataset.map(augment_image, num_parallel_calls=AUTOTUNE)

    dataset = dataset.batch(batch_size).prefetch(AUTOTUNE)
    return dataset


def get_ds1_datasets(batch_size=BATCH_SIZE):
    """Lay train/val/test datasets cho DS1 tu duong dan truc tiep."""
    train_real = DS1_SOURCE_REAL
    train_fake = DS1_SOURCE_FAKE
    valid_real = DS1_VALID_REAL
    valid_fake = DS1_VALID_FAKE
    test_real = DS1_SOURCE_REAL.replace("train", "test")
    test_fake = DS1_SOURCE_FAKE.replace("train", "test")

    train_ds = create_dataset_from_dir(train_real, train_fake, is_train=True, batch_size=batch_size)
    valid_ds = create_dataset_from_dir(valid_real, valid_fake, is_train=False, batch_size=batch_size)
    test_ds = create_dataset_from_dir(test_real, test_fake, is_train=False, batch_size=batch_size)

    return train_ds, valid_ds, test_ds


def get_ds2_test_dataset(batch_size=BATCH_SIZE):
    """Lay test dataset cho DS2 (cross-dataset evaluation)."""
    test_real = DS2_TEST_REAL
    test_fake = DS2_TEST_FAKE
    test_ds = create_dataset_from_dir(test_real, test_fake, is_train=False, batch_size=batch_size)
    return test_ds


def get_dataset_cardinalities(train_ds, valid_ds, test_ds):
    """Tinh so luong mau trong moi tap."""
    def count_samples(ds):
        if ds is None:
            return 0
        count = 0
        for batch in ds:
            count += batch[0].shape[0]
        return count

    return {
        "train": count_samples(train_ds),
        "val": count_samples(valid_ds),
        "test": count_samples(test_ds),
    }


if __name__ == "__main__":
    print("Kiem tra cau truc du lieu...")
    for d in [DS1_SOURCE_REAL, DS1_SOURCE_FAKE,
              DS1_VALID_REAL, DS1_VALID_FAKE,
              DS2_TEST_REAL, DS2_TEST_FAKE]:
        if os.path.exists(d):
            n = len(os.listdir(d))
            print(f"  {d}: {n} anh")
        else:
            print(f"  {d}: CHUA TON TAI")
    print("Hoan tat kiem tra.")
