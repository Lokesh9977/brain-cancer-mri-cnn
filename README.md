# Brain Cancer MRI Classification using CNN

A complete, end-to-end deep learning pipeline that classifies brain MRI
scans into tumor categories using a Convolutional Neural Network built
with **TensorFlow / Keras**.

Classes (from the public Kaggle "Brain Tumor MRI Dataset"):
- `glioma`
- `meningioma`
- `notumor` (no tumor)
- `pituitary`

---

## 1. Folder Structure

```
Brain_Cancer_CNN/
│
├── dataset/                 # MRI images (downloaded automatically, see below)
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── models/                  # Saved trained models + label mapping
│   ├── best_model.keras
│   ├── brain_cancer_cnn_final.keras
│   └── class_indices.json
│
├── outputs/                 # All generated plots/reports from training
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── classification_report.txt
│   └── metrics_summary.txt
│
├── train.py                 # Main training + evaluation pipeline
├── predict.py                # Run predictions on custom MRI images
├── preprocess.py             # Dataset download + generators (resize/normalize/augment)
├── model.py                  # CNN architecture definition
├── utils.py                  # Metrics, plotting, class-index helpers
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 2. File-by-File Explanation

### `preprocess.py`
- **`download_dataset()`** — Automatically downloads the Kaggle "Brain
  Tumor MRI Dataset" using `kagglehub` (no manual zip download needed).
- **`download_dataset_via_cli()`** — Alternative download method using the
  official `kaggle` CLI, for environments where `kagglehub` isn't available.
- **`split_dataset()`** — Optional helper if your dataset is a single flat
  folder of class subfolders; automatically creates an 80/20
  `Training/` / `Testing/` split.
- **`get_data_generators()`** — Builds three `ImageDataGenerator` flows:
  - **Resize**: all images resized to `150x150` (`target_size`).
  - **Normalize**: `rescale=1./255` maps pixel values to `[0, 1]`.
  - **Augmentation** (training set only): rotation, width/height shift,
    shear, zoom, horizontal flip, brightness jitter — this reduces
    overfitting and improves generalization on unseen scans.
  - Validation and test generators only normalize (no augmentation), so
    evaluation reflects real-world performance.

### `model.py`
- **`build_cnn_model()`** — Defines a 4-block CNN:
  - Each block = `Conv2D → BatchNorm → Conv2D → BatchNorm → MaxPool → Dropout`
  - Filter depth grows `32 → 64 → 128 → 256` to capture increasingly
    abstract features.
  - `GlobalAveragePooling2D` replaces a large Flatten layer, reducing
    parameters and overfitting risk.
  - Dense classifier head (256 units, L2 regularization, Dropout 0.5)
    followed by a `Softmax` output layer sized to `num_classes`.

### `train.py`
The main pipeline. Running it will:
1. Load and preprocess data (`preprocess.get_data_generators`)
2. Build the CNN (`model.build_cnn_model`)
3. Compile with `Adam` optimizer + `categorical_crossentropy` loss
4. Train with:
   - `EarlyStopping` (stops if val_loss stagnates)
   - `ReduceLROnPlateau` (lowers learning rate on plateau)
   - `ModelCheckpoint` (saves best model by val_accuracy)
5. Evaluate on the **held-out test set**
6. Compute **Accuracy, Precision, Recall, F1-score** (macro + weighted)
7. Generate and save:
   - Confusion Matrix (`outputs/confusion_matrix.png`)
   - ROC Curves, one-vs-rest, multi-class (`outputs/roc_curve.png`)
   - Classification Report (`outputs/classification_report.txt`)
8. Plot and save Accuracy/Loss curves (`outputs/accuracy_plot.png`, `outputs/loss_plot.png`)
9. Save the final trained model to `models/brain_cancer_cnn_final.keras`
   and the best checkpoint to `models/best_model.keras`

### `predict.py`
- Loads a trained model + the `class_indices.json` label mapping.
- Accepts a single `--image` or a whole `--folder` of custom MRI images.
- Applies the **same preprocessing** used in training (resize + normalize)
  before predicting.
- Prints the predicted class, confidence %, and full class probability
  breakdown; optionally displays the image with its predicted label.

### `utils.py`
Shared helper functions used by both `train.py` and `predict.py`:
- `plot_training_history()` — accuracy/loss curve plots
- `plot_confusion_matrix()` — heatmap confusion matrix
- `plot_roc_curves()` — multi-class ROC curves with AUC
- `compute_metrics()` — accuracy/precision/recall/F1 (macro + weighted)
- `save_classification_report()` — writes sklearn's classification report to disk
- `save_class_indices()` / `load_class_indices()` — persists the
  class-name ↔ index mapping so `predict.py` can label predictions
  correctly

### `requirements.txt`
All Python dependencies pinned to tested versions.

### `.gitignore`
Excludes the dataset, trained model binaries, generated outputs, Kaggle
credentials, and standard Python/IDE artifacts from version control.

---

## 3. Setup & Terminal Commands

### Step 1 — Create environment and install dependencies
```bash
cd Brain_Cancer_CNN
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Configure Kaggle API credentials
1. Go to https://www.kaggle.com/ → Account → **Create New API Token**.
   This downloads a `kaggle.json` file.
2. Place it at:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
3. Restrict permissions (Linux/Mac):
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

### Step 3 — Download the dataset automatically
Option A — using `kagglehub` (recommended, no manual unzip):
```bash
python preprocess.py --download
```

Option B — using the official Kaggle CLI:
```bash
python preprocess.py --download-cli
```

Both commands populate the `dataset/` folder with `Training/` and
`Testing/` subfolders, each containing the 4 class folders.

> If your downloaded dataset instead has a single flat folder of classes
> (no train/test split), run the split helper from a Python shell:
> ```python
> from preprocess import split_dataset
> split_dataset("dataset/raw_folder")
> ```

### Step 4 — Train the model
```bash
python train.py --epochs 25 --batch_size 32
```
This runs the full pipeline: training → evaluation → metrics → plots →
model saving. All artifacts land in `outputs/` and `models/`.

Optional flags:
```bash
python train.py --epochs 40 --batch_size 16 --img_size 224 --lr 0.0005
```

### Step 5 — Predict on a custom MRI image
```bash
python predict.py --image path/to/your_scan.jpg
```

Predict on an entire folder of images:
```bash
python predict.py --folder path/to/folder_of_scans/
```

Run headless (no matplotlib window, useful on servers):
```bash
python predict.py --image path/to/scan.jpg --no_display
```

---

## 4. Outputs Generated After Training

| File | Description |
|---|---|
| `outputs/accuracy_plot.png` | Training vs validation accuracy per epoch |
| `outputs/loss_plot.png` | Training vs validation loss per epoch |
| `outputs/confusion_matrix.png` | Confusion matrix heatmap on test set |
| `outputs/roc_curve.png` | One-vs-rest ROC curves + AUC per class |
| `outputs/classification_report.txt` | Precision/Recall/F1 per class |
| `outputs/metrics_summary.txt` | Overall accuracy/precision/recall/F1 |
| `models/best_model.keras` | Best checkpoint by validation accuracy |
| `models/brain_cancer_cnn_final.keras` | Final trained model |
| `models/class_indices.json` | Class name ↔ index mapping (needed by predict.py) |

---

## 5. Notes & Tips

- **GPU acceleration**: TensorFlow will automatically use a GPU if
  available (CUDA/cuDNN installed). Training on CPU is possible but
  slower — reduce `--epochs` or `--batch_size` if needed.
- **Overfitting**: the augmentation pipeline, dropout layers, batch
  normalization, and `EarlyStopping` are all included specifically to
  reduce overfitting on the relatively small MRI dataset.
- **Class imbalance**: if your dataset has significantly different
  numbers of images per class, consider adding `class_weight` to
  `model.fit()` in `train.py`, computed via
  `sklearn.utils.class_weight.compute_class_weight`.
- **This is a research/educational project.** It is **not** a certified
  diagnostic tool and must never be used for real clinical
  decision-making without rigorous validation and regulatory approval.

---

## 6. Dataset Citation

Nickparvar, Masoud. "Brain Tumor MRI Dataset." Kaggle.
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
