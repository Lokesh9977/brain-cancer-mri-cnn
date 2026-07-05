"""
utils.py
--------
Shared helper functions used by train.py and predict.py:
    - plot_training_history(): accuracy/loss curves
    - plot_confusion_matrix(): heatmap of confusion matrix
    - plot_roc_curves(): multi-class ROC curves (one-vs-rest)
    - save_classification_report(): text file with precision/recall/f1
    - compute_metrics(): accuracy, precision, recall, f1 (macro-averaged)
    - save_class_indices() / load_class_indices(): persist label mapping
"""

import os
import json

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


# --------------------------------------------------------------------------
# Training curves
# --------------------------------------------------------------------------
def plot_training_history(history, output_dir="outputs"):
    """
    Plots and saves training vs validation accuracy and loss curves.
    """
    os.makedirs(output_dir, exist_ok=True)

    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    # Accuracy plot
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, acc, label="Training Accuracy", marker="o")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", marker="o")
    plt.title("Model Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_plot.png"), dpi=150)
    plt.close()

    # Loss plot
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, loss, label="Training Loss", marker="o")
    plt.plot(epochs_range, val_loss, label="Validation Loss", marker="o")
    plt.title("Model Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_plot.png"), dpi=150)
    plt.close()

    print(f"Saved accuracy_plot.png and loss_plot.png to {output_dir}/")


# --------------------------------------------------------------------------
# Confusion matrix
# --------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, class_names, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"Saved confusion_matrix.png to {output_dir}/")
    return cm


# --------------------------------------------------------------------------
# ROC curves (multi-class, one-vs-rest)
# --------------------------------------------------------------------------
def plot_roc_curves(y_true, y_pred_probs, class_names, output_dir="outputs"):
    """
    Plots one-vs-rest ROC curves for each class plus micro-average.

    Args:
        y_true: array of integer true labels, shape (n_samples,)
        y_pred_probs: array of predicted probabilities, shape (n_samples, n_classes)
        class_names: list of class name strings
    """
    os.makedirs(output_dir, exist_ok=True)

    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average ROC curve
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        plt.plot(
            fpr[i], tpr[i],
            label=f"{class_names[i]} (AUC = {roc_auc[i]:.3f})",
        )
    plt.plot(
        fpr["micro"], tpr["micro"],
        label=f"micro-average (AUC = {roc_auc['micro']:.3f})",
        linestyle="--", color="black", linewidth=2,
    )
    plt.plot([0, 1], [0, 1], linestyle=":", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (One-vs-Rest)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
    plt.close()

    print(f"Saved roc_curve.png to {output_dir}/")
    return roc_auc


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """
    Returns a dict with accuracy, macro-precision, macro-recall, macro-f1.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    return metrics


def save_classification_report(y_true, y_pred, class_names, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

    path = os.path.join(output_dir, "classification_report.txt")
    with open(path, "w") as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(report)

    print(report)
    print(f"Saved classification_report.txt to {output_dir}/")
    return report


# --------------------------------------------------------------------------
# Class index persistence (so predict.py knows label <-> index mapping)
# --------------------------------------------------------------------------
def save_class_indices(class_indices, output_dir="models"):
    os.makedirs(output_dir, exist_ok=True)
    # class_indices is {class_name: index} -> invert to {index: class_name}
    idx_to_class = {v: k for k, v in class_indices.items()}
    path = os.path.join(output_dir, "class_indices.json")
    with open(path, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"Saved class index mapping to {path}")


def load_class_indices(path="models/class_indices.json"):
    with open(path, "r") as f:
        idx_to_class = json.load(f)
    # JSON keys are strings; convert back to int keys
    return {int(k): v for k, v in idx_to_class.items()}
