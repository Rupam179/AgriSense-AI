"""
Loads the trained model and predicts disease class + confidence for a
single image. Falls back to a mock prediction if no model file is found
(useful for demo deployments without a trained model).
"""

import os
import random
import numpy as np

_model = None
_class_names = None

MOCK_CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
]

MODEL_PATH = "models/crop_disease_model.keras"
CLASS_NAMES_PATH = "models/class_names.txt"


def _load():
    global _model, _class_names
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            return None, MOCK_CLASSES
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        _class_names = open(CLASS_NAMES_PATH).read().splitlines()
    return _model, _class_names


def predict_disease(img_path: str):
    model, class_names = _load()

    if model is None:
        # Mock prediction for demo deployments without a trained model
        label = random.choice(class_names)
        confidence = round(random.uniform(0.75, 0.97), 4)
        return label, confidence

    import tensorflow as tf
    img = tf.keras.utils.load_img(img_path, target_size=(224, 224))
    arr = tf.keras.utils.img_to_array(img)
    arr = tf.expand_dims(arr, 0)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    return class_names[idx], float(preds[idx])


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/sample.jpg"
    label, confidence = predict_disease(path)
    print(f"Prediction: {label} ({confidence:.2%})")
