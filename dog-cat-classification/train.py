"""
train.py
========
Trains a Convolutional Neural Network (CNN) with EXACTLY THREE Conv2D layers
to classify images as Cat (0) or Dog (1), evaluates it and saves everything.

Run (from the project folder):
    python train.py                    # default: 15 epochs
    python train.py --epochs 25        # choose the number of epochs
    python train.py --limit_per_class 2000   # quick run with fewer images

What this script produces:
    models/dog_cat_cnn_model.keras     the trained model
    outputs/accuracy_plot.png          training vs validation accuracy
    outputs/loss_plot.png              training vs validation loss
    outputs/confusion_matrix.png       confusion matrix on the test set
    outputs/metrics.json               accuracy, precision, recall, F1-score
    outputs/classification_report.txt  per-class report
    outputs/training_history.csv       accuracy/loss of every epoch
"""

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# predict.py holds the settings and preprocessing shared with the web app
from predict import BASE_DIR, CLASS_NAMES, IMG_SIZE, MODEL_PATH, resize_image

OUTPUT_DIR = BASE_DIR / "outputs"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------
# STEP 1 - Find the images and decide which are cats and which are dogs
# ----------------------------------------------------------------------------
def label_from_path(path):
    """Return 0 for cat, 1 for dog, None if we cannot tell.

    Works with both common Kaggle layouts:
      * file names such as   cat.123.jpg  /  dog.45.jpg
      * folders named        cats/  and  dogs/
    """
    name = path.name.lower()
    folder = path.parent.name.lower()
    if name.startswith("cat"):
        return 0
    if name.startswith("dog"):
        return 1
    if folder.startswith("cat"):
        return 0
    if folder.startswith("dog"):
        return 1
    return None


def list_labeled_files(data_dir, limit_per_class=None, seed=42):
    """Collect every labelled image path inside data_dir (including sub-folders)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    paths, labels = [], []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            label = label_from_path(path)
            if label is not None:
                paths.append(path)
                labels.append(label)

    # Optional: keep only N images per class (useful for quick experiments)
    if limit_per_class:
        rng = random.Random(seed)
        keep = []
        for cls in (0, 1):
            idx = [i for i, lab in enumerate(labels) if lab == cls]
            rng.shuffle(idx)
            keep.extend(idx[:limit_per_class])
        keep.sort()
        paths = [paths[i] for i in keep]
        labels = [labels[i] for i in keep]

    return paths, labels


# ----------------------------------------------------------------------------
# STEP 2 - Load images, resize to 128x128 (corrupted images are skipped)
# ----------------------------------------------------------------------------
def load_dataset(data_dir, limit_per_class=None, seed=42):
    paths, labels = list_labeled_files(data_dir, limit_per_class, seed)
    if len(paths) == 0:
        raise RuntimeError(
            f"No cat/dog images found in '{data_dir}'.\n"
            "Download the Kaggle 'Dogs vs Cats' dataset and extract it into the "
            "dataset folder (see README.md)."
        )

    print(f"Found {len(paths)} labelled images. Loading and resizing to "
          f"{IMG_SIZE}x{IMG_SIZE} ...")

    images = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    good_labels = []
    skipped = 0
    for i, (path, label) in enumerate(zip(paths, labels), start=1):
        try:
            with Image.open(path) as img:
                images[len(good_labels)] = resize_image(img)
            good_labels.append(label)
        except Exception:  # corrupted file -> skip it
            skipped += 1
        if i % 2000 == 0:
            print(f"  loaded {i}/{len(paths)}")

    images = images[: len(good_labels)]
    labels = np.array(good_labels, dtype=np.float32)
    print(f"Loaded {len(labels)} images (skipped {skipped} unreadable files). "
          f"Cats: {int((labels == 0).sum())}, Dogs: {int((labels == 1).sum())}")

    if (labels == 0).sum() < 2 or (labels == 1).sum() < 2:
        raise RuntimeError("Need at least 2 cat images and 2 dog images to train.")
    return images, labels


# ----------------------------------------------------------------------------
# STEP 3 - Build the tf.data pipelines (normalization + augmentation)
# ----------------------------------------------------------------------------
def build_augmentation():
    """Random changes applied ONLY to training images, so the model learns to
    recognise cats/dogs even when they are flipped, rotated, zoomed or shifted."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )


def make_datasets(x_train, y_train, x_test, y_test, batch_size, seed):
    augment = build_augmentation()

    def normalize(images, labels):
        # Pixel values 0-255  ->  0.0-1.0
        return tf.cast(images, tf.float32) / 255.0, labels

    def augment_batch(images, labels):
        images = augment(images, training=True)
        return tf.clip_by_value(images, 0.0, 1.0), labels

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(2048, seed=seed)
        .batch(batch_size)
        .map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        .map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)  # training only
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, test_ds


# ----------------------------------------------------------------------------
# STEP 4 - The CNN model (exactly THREE Conv2D layers)
# ----------------------------------------------------------------------------
def build_model(learning_rate=0.001):
    model = keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),          # 128 x 128 x 3

            layers.Conv2D(32, (3, 3), activation="relu"),         # Conv layer 1
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), activation="relu"),         # Conv layer 2
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(128, (3, 3), activation="relu"),        # Conv layer 3
            layers.MaxPooling2D((2, 2)),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),                # 0 = Cat, 1 = Dog
        ],
        name="dog_cat_cnn",
    )

    # Safety check: the project requires exactly three convolutional layers
    n_conv = sum(isinstance(layer, layers.Conv2D) for layer in model.layers)
    assert n_conv == 3, f"Expected exactly 3 Conv2D layers, found {n_conv}"

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ----------------------------------------------------------------------------
# STEP 5 - Plots and evaluation
# ----------------------------------------------------------------------------
def save_history_plots(history_df):
    epochs = range(1, len(history_df) + 1)

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history_df["accuracy"], marker="o", label="Training accuracy")
    plt.plot(epochs, history_df["val_accuracy"], marker="o", label="Validation accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_plot.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history_df["loss"], marker="o", label="Training loss")
    plt.plot(epochs, history_df["val_loss"], marker="o", label="Validation loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_plot.png", dpi=150)
    plt.close()


def evaluate_model(model, test_ds, y_test):
    """Predict on the test set and compute all required metrics."""
    probabilities = model.predict(test_ds, verbose=0).ravel()
    y_pred = (probabilities >= 0.5).astype(int)   # >= 0.5 -> Dog
    y_true = y_test.astype(int)

    # "Dog" (label 1) is treated as the positive class for precision/recall/F1
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_samples": int(len(y_true)),
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    )

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    return metrics, cm, report


# ----------------------------------------------------------------------------
# STEP 6 - Put everything together
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train the Dog-Cat CNN.")
    parser.add_argument("--data_dir", default=str(BASE_DIR / "dataset"),
                        help="folder that contains the dog and cat images")
    parser.add_argument("--epochs", type=int, default=15, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--limit_per_class", type=int, default=None,
                        help="use only N images per class (quick experiments)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)   # same results every run
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"TensorFlow version: {tf.__version__}")

    # 1) Load images
    images, labels = load_dataset(args.data_dir, args.limit_per_class, args.seed)

    # 2) 80% training / 20% testing (same cat:dog ratio in both parts)
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=args.seed
    )
    del images  # free memory
    print(f"Training images: {len(x_train)} | Testing images: {len(x_test)}")

    # 3) Pipelines (normalization + augmentation)
    train_ds, test_ds = make_datasets(
        x_train, y_train, x_test, y_test, args.batch_size, args.seed
    )
    del x_train, x_test

    # 4) Build and show the model
    model = build_model(args.learning_rate)
    model.summary()

    # 5) Train (the test split is used as the validation data after every epoch)
    print(f"\nTraining for {args.epochs} epochs ...\n")
    history = model.fit(train_ds, validation_data=test_ds, epochs=args.epochs,
                        shuffle=False)  # data is already shuffled by tf.data

    # 6) Save the model
    model.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    # 7) Show and save training history
    history_df = pd.DataFrame(history.history)
    history_df.index = range(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(OUTPUT_DIR / "training_history.csv")
    print("\nTraining history:")
    print(history_df.round(4).to_string())
    save_history_plots(history_df)

    # 8) Evaluate on the test set
    metrics, cm, report = evaluate_model(model, test_ds, y_test)
    print("\n================ EVALUATION (test set) ================")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}   (positive class = Dog)")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print("\nConfusion matrix [rows = actual, columns = predicted]:")
    print(pd.DataFrame(cm, index=[f"actual {c}" for c in CLASS_NAMES],
                       columns=[f"pred {c}" for c in CLASS_NAMES]))
    print("\nClassification report:\n" + report)
    print(f"Plots and metrics saved in: {OUTPUT_DIR}")
    print("\nNext step:  streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError) as err:
        print(f"\nERROR: {err}")
        sys.exit(1)
