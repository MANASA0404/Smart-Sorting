"""
Smart Sorting: Transfer Learning for Identifying Rotten Fruits and Vegetables
Model Training Script using VGG16 Transfer Learning

This script trains a deep learning model to classify 28 classes of
healthy and rotten fruits/vegetables using VGG16 as a feature extractor.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 28
MODEL_SAVE_PATH = "healthy_vs_rotten.h5"

# Class names (must match dataset folder names in alphabetical order)
CLASS_NAMES = [
    "Apple__Healthy", "Apple__Rotten",
    "Banana__Healthy", "Banana__Rotten",
    "Bellpepper__Healthy", "Bellpepper__Rotten",
    "Carrot__Healthy", "Carrot__Rotten",
    "Cucumber__Healthy", "Cucumber__Rotten",
    "Grape__Healthy", "Grape__Rotten",
    "Guava__Healthy", "Guava__Rotten",
    "Jujube__Healthy", "Jujube__Rotten",
    "Mango__Healthy", "Mango__Rotten",
    "Orange__Healthy", "Orange__Rotten",
    "Pomegranate__Healthy", "Pomegranate__Rotten",
    "Potato__Healthy", "Potato__Rotten",
    "Strawberry__Healthy", "Strawberry__Rotten",
    "Tomato__Healthy", "Tomato__Rotten",
]


def build_data_generators(dataset_path):
    """
    Build training and validation data generators with augmentation.

    Args:
        dataset_path: Path to the root dataset directory containing
                      subfolders for each class.

    Returns:
        train_gen: Training data generator (80% of data)
        val_gen:   Validation data generator (20% of data)
    """
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        shear_range=0.2,
        validation_split=0.2,
    )

    train_gen = datagen.flow_from_directory(
        dataset_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        subset="training",
        shuffle=True,
    )

    val_gen = datagen.flow_from_directory(
        dataset_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        subset="validation",
        shuffle=False,
    )

    return train_gen, val_gen


def build_model():
    """
    Build the VGG16-based transfer learning model.

    Architecture:
        VGG16 (frozen) → Flatten → Dropout(0.5) → Dense(28, softmax)

    Returns:
        Compiled Keras Sequential model.
    """
    # Load pre-trained VGG16 without the top classification layers
    vgg_base = VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )

    # Freeze all convolutional layers
    for layer in vgg_base.layers:
        layer.trainable = False

    # Build Sequential model on top of VGG16
    model = Sequential([
        vgg_base,
        Flatten(),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax"),
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model(model, train_gen, val_gen):
    """
    Train the model with checkpointing and early stopping.

    Args:
        model:     Compiled Keras model
        train_gen: Training data generator
        val_gen:   Validation data generator

    Returns:
        history: Training history object
    """
    callbacks = [
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
    )

    return history


def plot_training_history(history):
    """Plot accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()
    print("\n[INFO] Training history plot saved as 'training_history.png'")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("  Smart Sorting — VGG16 Transfer Learning Trainer")
    print("=" * 60)

    # Get dataset path from user
    dataset_path = input(
        "\nEnter the path to the dataset directory "
        "(containing 28 class subfolders):\n> "
    ).strip()

    if not os.path.isdir(dataset_path):
        print(f"\n[ERROR] Directory not found: {dataset_path}")
        return

    # Build data generators
    print("\n[INFO] Loading dataset with augmentation ...")
    train_gen, val_gen = build_data_generators(dataset_path)

    print(f"[INFO] Training samples : {train_gen.samples}")
    print(f"[INFO] Validation samples: {val_gen.samples}")
    print(f"[INFO] Classes found     : {len(train_gen.class_indices)}")
    print(f"[INFO] Class mapping     : {train_gen.class_indices}")

    # Build model
    print("\n[INFO] Building VGG16 transfer learning model ...")
    model = build_model()
    model.summary()

    # Train
    print("\n[INFO] Starting training ...")
    history = train_model(model, train_gen, val_gen)

    # Evaluate
    print("\n[INFO] Evaluating on validation set ...")
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"\n{'=' * 40}")
    print(f"  Validation Loss     : {val_loss:.4f}")
    print(f"  Validation Accuracy : {val_acc * 100:.2f}%")
    print(f"{'=' * 40}")

    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"\n[INFO] Final model saved as '{MODEL_SAVE_PATH}'")

    # Plot training curves
    plot_training_history(history)

    print("\n[DONE] Training complete!")


if __name__ == "__main__":
    main()
