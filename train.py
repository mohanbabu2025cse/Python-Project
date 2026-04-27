"""
model/train.py
Train MobileNetV2 on PlantVillage (38 classes).

Usage:
    python model/train.py --data_dir dataset/plantvillage --epochs 25
"""

import os, argparse, json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE   = 224
BATCH_SIZE = 32


def build_model(n: int, fine_tune: bool = False) -> tf.keras.Model:
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:-30]:
            layer.trainable = False

    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(512, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(n, activation="softmax")(x)
    return tf.keras.Model(inp, out)


def get_generators(data_dir):
    train_aug = ImageDataGenerator(
        rescale=1./255, rotation_range=30,
        width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.15, zoom_range=0.25,
        horizontal_flip=True, brightness_range=[0.7, 1.3],
        validation_split=0.15,
    )
    val_aug = ImageDataGenerator(rescale=1./255, validation_split=0.15)

    train_gen = train_aug.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="training", seed=42,
    )
    val_gen = val_aug.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="validation", seed=42,
    )
    return train_gen, val_gen


def train(data_dir: str, save_dir: str, epochs: int):
    os.makedirs(save_dir, exist_ok=True)

    print("\n── Loading data ──────────────────────────────")
    train_gen, val_gen = get_generators(data_dir)
    n = len(train_gen.class_indices)
    print(f"   Classes: {n}  |  Train batches: {len(train_gen)}  |  Val batches: {len(val_gen)}")

    # Save class index map: {index: class_name}
    inv_map = {str(v): k for k, v in train_gen.class_indices.items()}
    with open(os.path.join(save_dir, "class_indices.json"), "w") as f:
        json.dump(inv_map, f, indent=2)
    print(f"[✓] class_indices.json saved ({n} classes)")

    cb = [
        callbacks.ModelCheckpoint(
            os.path.join(save_dir, "best_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, verbose=1),
    ]

    print("\n── Phase 1: Head training ────────────────────")
    model = build_model(n, fine_tune=False)
    model.compile(optimizer=optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=cb)

    print("\n── Phase 2: Fine-tuning ──────────────────────")
    model2 = build_model(n, fine_tune=True)
    model2.load_weights(os.path.join(save_dir, "best_model.keras"))
    model2.compile(optimizer=optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    history = model2.fit(train_gen, validation_data=val_gen, epochs=max(5, epochs//2), callbacks=cb)

    final_path = os.path.join(save_dir, "plant_disease_model.keras")
    model2.save(final_path)

    val_loss, val_acc = model2.evaluate(val_gen, verbose=0)
    print(f"\n[✓] Final val accuracy: {val_acc:.4f}")

    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump({"val_accuracy": float(val_acc), "val_loss": float(val_loss), "classes": n}, f, indent=2)

    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"), dpi=120)
    print(f"[✓] Training complete. Model saved to {final_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  default="dataset/plantvillage")
    parser.add_argument("--save_dir",  default="model/saved")
    parser.add_argument("--epochs",    type=int, default=25)
    args = parser.parse_args()
    train(args.data_dir, args.save_dir, args.epochs)
