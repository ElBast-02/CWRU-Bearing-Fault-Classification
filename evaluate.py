"""Evaluate saved CNN weights on the run's held-out recordings."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from dataset import (
    CLASS_NAMES,
    DATA_DIR,
    RESULTS_DIR,
    SPLIT_LOADS,
    WINDOW_SIZE,
    load_recordings,
    make_windows,
    manifest,
    normalize,
    validate_split_loads,
)
from train import BATCH_SIZE, build_model, configure_tensorflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory with the saved training run and test outputs",
    )
    args = parser.parse_args()

    run_path = args.output_dir / "run.json"
    weights_path = args.output_dir / "model.weights.h5"
    if not run_path.is_file() or not weights_path.is_file():
        parser.error(
            f"Training artifacts missing in {args.output_dir}. Run train.py first."
        )
    metadata = json.loads(run_path.read_text(encoding="utf-8"))
    try:
        split_loads = validate_split_loads(metadata.get("split_loads_hp", SPLIT_LOADS))
    except (TypeError, ValueError) as exc:
        parser.error(f"Invalid saved motor-load split: {exc}")
    records = load_recordings(args.data_dir, split_loads)
    if (
        metadata["recordings"] != manifest(records)
        or metadata["class_names"] != list(CLASS_NAMES)
        or metadata["window_size"] != WINDOW_SIZE
    ):
        parser.error("Dataset or preprocessing does not match the saved training run.")

    x_test, y_test = make_windows(records["test"])
    x_test = normalize(x_test, metadata["mean"], metadata["std"])
    tf = configure_tensorflow(metadata["seed"])
    model = build_model(tf)
    model.optimizer.build(model.trainable_variables)
    model.load_weights(weights_path)
    probabilities = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    counts = [r.metadata["windows"] for r in records["test"]]
    per_recording = []
    start = 0
    for record, count in zip(records["test"], counts):
        stop = start + count
        per_recording.append(
            {
                "file": record.metadata["file"],
                "class_name": record.metadata["class_name"],
                "windows": count,
                "accuracy": float(
                    np.mean(y_test[start:stop] == predictions[start:stop])
                ),
            }
        )
        start = stop
    metrics = {
        "test_accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "test_loads_hp": split_loads["test"],
        "test_windows": len(y_test),
        "class_order": list(CLASS_NAMES),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "per_recording": per_recording,
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=25
    )
    test_loads = ", ".join(map(str, split_loads["test"]))
    ax.set_title(f"Held-out test set ({test_loads} HP)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    (args.output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (args.output_dir / "classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    print(report_text)
    print(
        f"Test accuracy: {metrics['test_accuracy']:.2%} ({len(y_test)} windows at {test_loads} HP)"
    )
    print(f"Saved test results to {args.output_dir}")


if __name__ == "__main__":
    main()
