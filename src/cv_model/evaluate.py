"""
Generates accuracy, F1-score, and confusion matrix for your report.

Usage:
    python -m src.cv_model.evaluate
"""

import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = "data/raw/plantvillage dataset/color"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def main():
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=42,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE
    )
    class_names = val_ds.class_names

    model = tf.keras.models.load_model("models/crop_disease_model.keras")

    y_true, y_pred = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("docs/confusion_matrix.png")
    print("Saved confusion matrix to docs/confusion_matrix.png")


if __name__ == "__main__":
    main()
