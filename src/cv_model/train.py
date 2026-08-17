"""
Trains a crop-disease classifier on the PlantVillage dataset using
transfer learning (MobileNetV2). Run this after placing the dataset
in data/raw/<class_name>/<images>.

Usage:
    python -m src.cv_model.train
"""

import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = "data/raw/plantvillage dataset/color"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
FINE_TUNE_EPOCHS = 5


def build_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="training", seed=42,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=42,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE
    )
    return train_ds, val_ds


def build_model(num_classes):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def main():
    train_ds, val_ds = build_datasets()
    class_names = train_ds.class_names
    print(f"Found {len(class_names)} classes:", class_names)

    with open("models/class_names.txt", "w") as f:
        f.write("\n".join(class_names))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    model, base_model = build_model(len(class_names))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    print("\n--- Stage 1: training with frozen base ---")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    print("\n--- Stage 2: fine-tuning top layers ---")
    base_model.trainable = True
    # freeze all but the last ~30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS)

    model.save("models/crop_disease_model.keras")
    print("\nModel saved to models/crop_disease_model.keras")


if __name__ == "__main__":
    main()
