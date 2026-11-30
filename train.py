"""Train the approved 1D CNN and save the validation-selected weights."""

import argparse
import json
from pathlib import Path

from dataset import (
    CLASS_NAMES,
    DATA_DIR,
    RESULTS_DIR,
    WINDOW_SIZE,
    add_split_arguments,
    load_recordings,
    make_windows,
    manifest,
    normalize,
    print_summary,
    split_from_arguments,
)

BATCH_SIZE = 32


def configure_tensorflow(seed):
    import os

    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    return tf


def build_model(tf):
    layers = tf.keras.layers
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(WINDOW_SIZE, 1)),
            layers.Conv1D(32, 3, activation="relu"),
            layers.MaxPooling1D(2),
            layers.Conv1D(64, 3, activation="relu"),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_curves(history, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    for metric in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, history[metric], label="Training")
        ax.plot(epochs, history[f"val_{metric}"], label="Validation")
        ax.set(
            xlabel="Epoch",
            ylabel=metric.capitalize(),
            title=f"Training and validation {metric}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{metric}.png", dpi=150)
        plt.close(fig)


def train_and_save(records, output_dir, epochs, seed, split_loads):
    print_summary(records)
    x_train, y_train = make_windows(records["train"])
    x_val, y_val = make_windows(records["validation"])
    mean, std = float(x_train.mean()), float(x_train.std())
    x_train = normalize(x_train, mean, std)
    x_val = normalize(x_val, mean, std)

    tf = configure_tensorflow(seed)
    model = build_model(tf)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=2,
    ).history

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(output_dir / "model.weights.h5")
    save_curves(history, output_dir)
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    metadata = {
        "seed": seed,
        "tensorflow_version": tf.__version__,
        "requested_epochs": epochs,
        "epochs_run": len(history["loss"]),
        "best_epoch": early_stopping.best_epoch + 1,
        "window_size": WINDOW_SIZE,
        "class_names": list(CLASS_NAMES),
        "split_loads_hp": split_loads,
        "mean": mean,
        "std": std,
        "recordings": manifest(records),
    }
    (output_dir / "run.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Saved epoch {metadata['best_epoch']} weights and training results to {output_dir}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    add_split_arguments(parser)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    split_loads = split_from_arguments(parser, args)
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("Choose a new or empty --output-dir to preserve existing results.")
    records = load_recordings(args.data_dir, split_loads)
    train_and_save(records, args.output_dir, args.epochs, args.seed, split_loads)


if __name__ == "__main__":
    main()
