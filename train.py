"""
train.py
--------
Main entry point that:
    1. Loads data using preprocess.get_data_generators()
    2. Builds the CNN using model.build_cnn_model()
    3. Trains with EarlyStopping / ReduceLROnPlateau / ModelCheckpoint
    4. Evaluates on the held-out test set
    5. Computes Accuracy, Precision, Recall, F1
    6. Generates Confusion Matrix, ROC Curve, Classification Report
    7. Plots accuracy/loss curves
    8. Saves the trained model + class index mapping

Run:
    python train.py
    python train.py --epochs 30 --batch_size 32
"""

import os
import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from preprocess import get_data_generators, IMG_SIZE, BATCH_SIZE, TRAIN_DIR, TEST_DIR
from model import build_cnn_model
from utils import (
    plot_training_history,
    plot_confusion_matrix,
    plot_roc_curves,
    compute_metrics,
    save_classification_report,
    save_class_indices,
)

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Brain Cancer MRI CNN Classifier")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--img_size", type=int, default=IMG_SIZE[0], help="Image size (square)")
    parser.add_argument("--train_dir", type=str, default=TRAIN_DIR, help="Path to training data")
    parser.add_argument("--test_dir", type=str, default=TEST_DIR, help="Path to test data")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    return parser.parse_args()


def main():
    args = parse_args()
    img_size = (args.img_size, args.img_size)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading & preprocessing data")
    print("=" * 60)
    train_gen, val_gen, test_gen, class_indices = get_data_generators(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        img_size=img_size,
        batch_size=args.batch_size,
    )
    class_names = list(class_indices.keys())
    num_classes = len(class_names)
    print(f"Detected classes: {class_indices}")

    save_class_indices(class_indices, output_dir=MODEL_DIR)

    print("=" * 60)
    print("STEP 2: Building CNN model")
    print("=" * 60)
    model = build_cnn_model(input_shape=(img_size[0], img_size[1], 3), num_classes=num_classes)
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    print("=" * 60)
    print("STEP 3: Training")
    print("=" * 60)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    print("=" * 60)
    print("STEP 4: Plotting training curves")
    print("=" * 60)
    plot_training_history(history, output_dir=OUTPUT_DIR)

    print("=" * 60)
    print("STEP 5: Evaluating on test set")
    print("=" * 60)
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    # Predict on the full test set
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes  # true labels in the same order as generator (shuffle=False)

    print("=" * 60)
    print("STEP 6: Metrics - Accuracy / Precision / Recall / F1")
    print("=" * 60)
    metrics = compute_metrics(y_true, y_pred)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    with open(os.path.join(OUTPUT_DIR, "metrics_summary.txt"), "w") as f:
        f.write("Test Metrics Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy (Keras): {test_acc:.4f}\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")

    print("=" * 60)
    print("STEP 7: Classification Report")
    print("=" * 60)
    save_classification_report(y_true, y_pred, class_names, output_dir=OUTPUT_DIR)

    print("=" * 60)
    print("STEP 8: Confusion Matrix")
    print("=" * 60)
    plot_confusion_matrix(y_true, y_pred, class_names, output_dir=OUTPUT_DIR)

    print("=" * 60)
    print("STEP 9: ROC Curves (one-vs-rest, multi-class)")
    print("=" * 60)
    plot_roc_curves(y_true, y_pred_probs, class_names, output_dir=OUTPUT_DIR)

    print("=" * 60)
    print("STEP 10: Saving final trained model")
    print("=" * 60)
    final_model_path = os.path.join(MODEL_DIR, "brain_cancer_cnn_final.keras")
    model.save(final_model_path)
    print(f"Final model saved to: {final_model_path}")
    print(f"Best checkpoint (by val_accuracy) saved to: {os.path.join(MODEL_DIR, 'best_model.keras')}")

    print("\nTraining pipeline complete. See the outputs/ folder for all plots and reports.")


if __name__ == "__main__":
    main()
