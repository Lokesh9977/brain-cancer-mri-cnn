"""
preprocess.py
--------------
Handles everything related to data:
  1. Automatic dataset download from Kaggle (via kagglehub or kaggle CLI).
  2. Building train / validation / test ImageDataGenerators.
  3. Resizing, normalization (rescale 1./255) and data augmentation.

The dataset used is the public Kaggle dataset:
    "Brain Tumor MRI Dataset" by masoudnickparvar
    https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

It contains 4 classes:
    glioma, meningioma, no_tumor (notumor), pituitary

Expected folder layout after download/extraction (this is what this script
produces automatically):

    dataset/
        Training/
            glioma/
            meningioma/
            notumor/
            pituitary/
        Testing/
            glioma/
            meningioma/
            notumor/
            pituitary/

If your dataset already has a different split (e.g. only one big folder),
use the `split_dataset()` helper below to create Training/ and Testing/
automatically with an 80/20 split.
"""

import os
import shutil
import random

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
IMG_SIZE = (150, 150)          # all images resized to this shape
BATCH_SIZE = 32
DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "Training")
TEST_DIR = os.path.join(DATASET_DIR, "Testing")
VALIDATION_SPLIT = 0.15         # fraction of Training data used for validation
SEED = 42


# --------------------------------------------------------------------------
# 1. Automatic dataset download
# --------------------------------------------------------------------------
def download_dataset():
    """
    Downloads the Brain Tumor MRI Dataset from Kaggle automatically using
    kagglehub (no manual zip extraction needed).

    Requirements:
        - A Kaggle account.
        - kaggle.json API token placed at ~/.kaggle/kaggle.json
          (Kaggle -> Account -> Create New API Token)
        - `pip install kagglehub kaggle`

    Usage:
        python preprocess.py --download
    """
    try:
        import kagglehub
    except ImportError:
        raise ImportError(
            "kagglehub is not installed. Run: pip install kagglehub"
        )

    print("Downloading dataset from Kaggle (masoudnickparvar/brain-tumor-mri-dataset)...")
    path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
    print(f"Dataset downloaded to cache: {path}")

    os.makedirs(DATASET_DIR, exist_ok=True)

    # kagglehub caches files elsewhere; copy/symlink relevant folders into ./dataset
    for item in os.listdir(path):
        src = os.path.join(path, item)
        dst = os.path.join(DATASET_DIR, item)
        if os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    print(f"Dataset ready at: {os.path.abspath(DATASET_DIR)}")
    print("Expected structure: dataset/Training/<class_name>/*.jpg, dataset/Testing/<class_name>/*.jpg")


def download_dataset_via_cli():
    """
    Alternative to kagglehub: use the official kaggle CLI.
    Equivalent terminal commands (also documented in README.md):

        pip install kaggle
        # place kaggle.json in ~/.kaggle/kaggle.json (chmod 600)
        kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p dataset --unzip
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    cmd = (
        f"kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset "
        f"-p {DATASET_DIR} --unzip"
    )
    print(f"Running: {cmd}")
    ret = os.system(cmd)
    if ret != 0:
        raise RuntimeError(
            "Kaggle CLI download failed. Ensure kaggle.json is configured "
            "at ~/.kaggle/kaggle.json and `kaggle` package is installed."
        )
    print(f"Dataset ready at: {os.path.abspath(DATASET_DIR)}")


# --------------------------------------------------------------------------
# 2. Optional helper: split a flat dataset into Training/Testing
# --------------------------------------------------------------------------
def split_dataset(source_dir, train_dir=TRAIN_DIR, test_dir=TEST_DIR, test_size=0.2):
    """
    If your dataset is a single folder of class subfolders (no train/test
    split), this creates a Training/ and Testing/ split automatically.

    source_dir/
        glioma/
        meningioma/
        notumor/
        pituitary/
    """
    random.seed(SEED)
    classes = [
        d for d in os.listdir(source_dir)
        if os.path.isdir(os.path.join(source_dir, d))
    ]

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = os.listdir(cls_path)
        random.shuffle(images)

        n_test = int(len(images) * test_size)
        test_images = images[:n_test]
        train_images = images[n_test:]

        for split_name, split_images in [("train", train_images), ("test", test_images)]:
            target_root = train_dir if split_name == "train" else test_dir
            target_dir = os.path.join(target_root, cls)
            os.makedirs(target_dir, exist_ok=True)
            for img_name in split_images:
                shutil.copy2(
                    os.path.join(cls_path, img_name),
                    os.path.join(target_dir, img_name),
                )

    print(f"Split complete. Training -> {train_dir}, Testing -> {test_dir}")


# --------------------------------------------------------------------------
# 3. Data generators: resize + normalize + augmentation
# --------------------------------------------------------------------------
def get_data_generators(
    train_dir=TRAIN_DIR,
    test_dir=TEST_DIR,
    img_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
):
    """
    Builds three generators:
      - train_generator      -> augmented + normalized + resized
      - validation_generator -> normalized + resized only (no augmentation)
      - test_generator       -> normalized + resized only (no augmentation, no shuffle)

    Returns:
        train_generator, val_generator, test_generator, class_indices
    """
    # Training generator: normalization + augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,             # normalize pixel values to [0, 1]
        rotation_range=15,             # augmentation: random rotation
        width_shift_range=0.1,         # augmentation: horizontal shift
        height_shift_range=0.1,        # augmentation: vertical shift
        shear_range=0.1,               # augmentation: shear transform
        zoom_range=0.15,               # augmentation: random zoom
        horizontal_flip=True,          # augmentation: mirror flip
        brightness_range=[0.85, 1.15], # augmentation: brightness jitter
        fill_mode="nearest",
        validation_split=validation_split,
    )

    # Validation/Test generators: only normalization, no augmentation
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=SEED,
    )

    val_datagen_split = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=validation_split,
    )
    validation_generator = val_datagen_split.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED,
    )

    test_generator = eval_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    class_indices = train_generator.class_indices  # e.g. {'glioma':0, 'meningioma':1, ...}

    return train_generator, validation_generator, test_generator, class_indices


if __name__ == "__main__":
    import sys

    if "--download" in sys.argv:
        download_dataset()
    elif "--download-cli" in sys.argv:
        download_dataset_via_cli()
    else:
        print(
            "Usage:\n"
            "  python preprocess.py --download       # download via kagglehub\n"
            "  python preprocess.py --download-cli   # download via kaggle CLI\n"
        )
