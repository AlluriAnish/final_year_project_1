from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

CLASS_NAMES = ["plastic", "metal", "glass", "organic"]
IMAGE_SIZE = (224, 224)


def build_model() -> keras.Model:
    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.12),
            layers.RandomContrast(0.12),
        ],
        name="augmentation",
    )
    model = keras.Sequential(
        [
            layers.Input(shape=(*IMAGE_SIZE, 3)),
            augmentation,
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(192, 3, padding="same", activation="relu"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.35),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ],
        name="waste_classifier",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the four-class waste image classifier.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Dataset root containing train/ and validation/.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("models/waste_classifier.keras"))
    args = parser.parse_args()

    train_dir = args.data / "train"
    validation_dir = args.data / "validation"
    for directory in (train_dir, validation_dir):
        missing = [name for name in CLASS_NAMES if not (directory / name).is_dir()]
        if missing:
            raise SystemExit(f"Missing class folders in {directory}: {', '.join(missing)}")

    train_data = keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        label_mode="int",
    )
    validation_data = keras.utils.image_dataset_from_directory(
        validation_dir,
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        label_mode="int",
        shuffle=False,
    )
    autotune = tf.data.AUTOTUNE
    train_data = train_data.prefetch(autotune)
    validation_data = validation_data.prefetch(autotune)

    model = build_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(args.output, monitor="val_loss", save_best_only=True),
    ]
    model.fit(train_data, validation_data=validation_data, epochs=args.epochs, callbacks=callbacks, shuffle=False)
    model.save(args.output)
    print(f"Saved model to {args.output.resolve()}")


if __name__ == "__main__":
    main()
