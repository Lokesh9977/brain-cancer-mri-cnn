"""
model.py
--------
Defines the CNN architecture used to classify brain MRI scans into
cancer categories (glioma, meningioma, no_tumor, pituitary).

Architecture summary:
    4 Conv2D blocks (Conv -> BatchNorm -> Conv -> BatchNorm -> MaxPool -> Dropout)
    with increasing filter depth (32 -> 64 -> 128 -> 256),
    followed by a Flatten + Dense classifier head with Dropout for
    regularization, and a final Softmax layer over num_classes.
"""

from tensorflow.keras import layers, models, regularizers


def build_cnn_model(input_shape=(150, 150, 3), num_classes=4):
    """
    Builds and returns a compiled-ready (uncompiled) Keras Sequential CNN.

    Args:
        input_shape: tuple, shape of input images (H, W, C)
        num_classes: int, number of output classes

    Returns:
        tf.keras.Model
    """
    model = models.Sequential(name="Brain_Cancer_CNN")

    # ---- Block 1 ----
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                             input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ---- Block 2 ----
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ---- Block 3 ----
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.3))

    # ---- Block 4 ----
    model.add(layers.Conv2D(256, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.3))

    # ---- Classifier head ----
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(256, activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


if __name__ == "__main__":
    # Quick sanity check: print model summary
    m = build_cnn_model()
    m.summary()
