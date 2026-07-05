"""
predict.py
----------
Loads the trained model and runs prediction on one or more custom MRI
images supplied by the user.

Usage:
    python predict.py --image path/to/scan.jpg
    python predict.py --image path/to/scan.jpg --model models/brain_cancer_cnn_final.keras
    python predict.py --folder path/to/folder_of_images/
"""

import os
import argparse
import json

import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

from utils import load_class_indices

DEFAULT_MODEL_PATH = "models/brain_cancer_cnn_final.keras"
DEFAULT_CLASS_INDEX_PATH = "models/class_indices.json"
IMG_SIZE = (150, 150)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict brain cancer category from an MRI image")
    parser.add_argument("--image", type=str, default=None, help="Path to a single MRI image")
    parser.add_argument("--folder", type=str, default=None, help="Path to a folder of MRI images")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to trained model (.keras or .h5)")
    parser.add_argument("--class_index_path", type=str, default=DEFAULT_CLASS_INDEX_PATH,
                         help="Path to class_indices.json produced during training")
    parser.add_argument("--img_size", type=int, default=IMG_SIZE[0], help="Model input image size")
    parser.add_argument("--no_display", action="store_true", help="Skip showing the image (headless mode)")
    return parser.parse_args()


def load_and_preprocess_image(image_path, img_size):
    """
    Loads an image from disk, resizes to img_size, normalizes to [0,1],
    and adds the batch dimension expected by the model.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size))
    img_normalized = img_resized.astype("float32") / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)  # shape (1, H, W, 3)
    return img_batch, img_rgb


def predict_single_image(model, image_path, idx_to_class, img_size, show=True):
    img_batch, img_rgb = load_and_preprocess_image(image_path, img_size)

    preds = model.predict(img_batch, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    pred_label = idx_to_class[pred_idx]
    confidence = float(preds[pred_idx])

    print(f"\nImage: {image_path}")
    print(f"Predicted class: {pred_label}  (confidence: {confidence * 100:.2f}%)")
    print("All class probabilities:")
    for idx, prob in enumerate(preds):
        print(f"  {idx_to_class[idx]:<15s}: {prob * 100:6.2f}%")

    if show:
        plt.figure(figsize=(5, 5))
        plt.imshow(img_rgb)
        plt.title(f"Predicted: {pred_label} ({confidence * 100:.1f}%)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return pred_label, confidence, preds


def main():
    args = parse_args()

    if args.image is None and args.folder is None:
        raise ValueError("You must supply either --image <path> or --folder <path>")

    print(f"Loading model from: {args.model}")
    model = tf.keras.models.load_model(args.model)

    print(f"Loading class index mapping from: {args.class_index_path}")
    idx_to_class = load_class_indices(args.class_index_path)

    show = not args.no_display

    if args.image:
        predict_single_image(model, args.image, idx_to_class, args.img_size, show=show)

    if args.folder:
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        image_files = [
            os.path.join(args.folder, f)
            for f in sorted(os.listdir(args.folder))
            if f.lower().endswith(valid_ext)
        ]
        if not image_files:
            print(f"No images found in folder: {args.folder}")
            return

        results = []
        for img_path in image_files:
            label, conf, _ = predict_single_image(model, img_path, idx_to_class, args.img_size, show=False)
            results.append((img_path, label, conf))

        print("\nSummary:")
        for img_path, label, conf in results:
            print(f"  {os.path.basename(img_path):<30s} -> {label:<15s} ({conf * 100:.2f}%)")


if __name__ == "__main__":
    main()
