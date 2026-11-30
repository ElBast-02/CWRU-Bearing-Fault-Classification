"""Evaluate one frozen CWRU checkpoint on the official 0.014-inch recordings."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import confusion_matrix, f1_score

from dataset import (
    CLASS_NAMES,
    FIRST_IDS,
    RESULTS_DIR,
    ROOT,
    WINDOW_SIZE,
    Recording,
    make_windows,
    normalize,
)
from train import BATCH_SIZE, build_model, configure_tensorflow

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAULT_IDS = (
    (169, 170, 171, 172),
    (185, 186, 187, 188),
    (197, 198, 199, 200),
)
OFFICIAL_TABLE = (
    "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data"
)
OFFICIAL_FILES = "https://engineering.case.edu/sites/default/files"
FAULT_LABELS = [1, 2, 3]
ALL_LABELS = list(range(len(CLASS_NAMES)))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prior_recordings(manifest_paths):
    files = {f"{first + load}.mat" for first in FIRST_IDS for load in range(4)}
    hashes = set()
    for path in manifest_paths:
        entries = read_json(path)["recordings"]
        if not entries:
            raise ValueError(f"Empty recording manifest: {path}")
        for entry in entries:
            files.add(Path(entry["file"]).name.casefold())
            hashes.add(entry["signal_sha256"])
    return files, hashes


def load_external(data_dir, files, hashes, groups=None, defect_inches=0.014):
    if groups is None:
        groups = tuple(
            (label, 6 if label == 3 else None, ids)
            for label, ids in enumerate(FAULT_IDS, start=1)
        )
    paths = list(data_dir.glob("*.mat"))
    reused = sorted(path.name for path in paths if path.name.casefold() in files)
    if reused:
        raise ValueError(
            f"Recordings already used in prior experiments: {', '.join(reused)}"
        )
    expected = {f"{recording_id}.mat" for _, _, ids in groups for recording_id in ids}
    found = {path.name for path in paths}
    if found != expected:
        raise ValueError(
            f"{data_dir}: missing {sorted(expected - found)}, unexpected {sorted(found - expected)}"
        )

    records = []
    seen_paths = set()
    seen_hashes = set()
    for label, position, ids in groups:
        for load, recording_id in enumerate(ids):
            path = data_dir / f"{recording_id}.mat"
            resolved = path.resolve()
            if resolved in seen_paths or resolved.name.casefold() in files:
                raise ValueError(f"Repeated or previously used recording path: {path}")
            seen_paths.add(resolved)
            channel = f"X{recording_id:03d}_DE_time"
            values = loadmat(path, variable_names=[channel]).get(channel)
            if (
                values is None
                or values.ndim != 2
                or 1 not in values.shape
                or values.dtype.kind not in "fiu"
            ):
                raise ValueError(
                    f"{path}: expected real numeric drive-end vector {channel}"
                )
            signal = values.ravel().astype("<f8")
            windows = signal.size // WINDOW_SIZE
            if not windows or not np.isfinite(signal).all() or np.ptp(signal) == 0:
                raise ValueError(
                    f"{path}: expected a finite, nonconstant signal with a full window"
                )
            digest = sha256(signal.tobytes()).hexdigest()
            if digest in hashes or digest in seen_hashes:
                raise ValueError(
                    f"Previously used or duplicate drive-end signal: {path}"
                )
            seen_hashes.add(digest)
            records.append(
                Recording(
                    {
                        "file": path.name,
                        "label": label,
                        "actual_class": CLASS_NAMES[label],
                        "load_hp": load,
                        "source_rate_hz": 12000,
                        "defect_inches": defect_inches,
                        "outer_race_position_clock": position,
                        "channel": channel,
                        "source_url": f"{OFFICIAL_FILES}/{path.name}",
                        "signal_sha256": digest,
                        "windows": windows,
                        "discarded_samples": signal.size % WINDOW_SIZE,
                    },
                    signal,
                )
            )
    return records


def fault_scores(matrix):
    """Score fault truth rows while retaining all four possible predictions."""
    matrix = np.asarray(matrix).copy()
    matrix[0, :] = 0
    truth, predictions = np.indices(matrix.shape)
    y_true = np.repeat(truth.ravel(), matrix.ravel())
    y_pred = np.repeat(predictions.ravel(), matrix.ravel())
    return {
        "windows": len(y_true),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=FAULT_LABELS, average="macro")
        ),
        "confusion_matrix": matrix[1:].tolist(),
    }


def evaluate_recordings(model, records, metadata):
    summaries, windows = [], []
    for record in records:
        x, labels = make_windows([record])
        probabilities = model.predict(
            normalize(x, metadata["mean"], metadata["std"]),
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        predictions = probabilities.argmax(axis=1)
        mean_scores = probabilities.mean(axis=0)
        recording_label = int(mean_scores.argmax())
        summaries.append(
            {
                **record.metadata,
                "predicted_class": CLASS_NAMES[recording_label],
                "confidence": float(mean_scores[recording_label]),
                "window_accuracy": float(np.mean(labels == predictions)),
            }
        )
        windows.extend(
            {
                "file": record.metadata["file"],
                "start_sample": i * WINDOW_SIZE,
                "actual_class": CLASS_NAMES[actual],
                "predicted_class": CLASS_NAMES[predicted],
                "confidence": float(scores[predicted]),
            }
            for i, (actual, predicted, scores) in enumerate(
                zip(labels, predictions, probabilities)
            )
        )
    return summaries, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "external_014")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results_external_014"
    )
    parser.add_argument(
        "--prior-manifest",
        type=Path,
        action="append",
        default=[],
        help="Additional run.json outside the project (repeatable)",
    )
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Choose a new --output-dir to preserve existing files.")

    try:
        manifest_paths = sorted(
            {
                path.resolve()
                for path in [
                    *ROOT.rglob("run.json"),
                    model_dir / "run.json",
                    *args.prior_manifest,
                ]
            }
        )
        metadata = read_json(model_dir / "run.json")
        if (
            metadata["class_names"] != list(CLASS_NAMES)
            or metadata["window_size"] != WINDOW_SIZE
        ):
            raise ValueError(
                "Saved class order or window size does not match the model."
            )
        records = load_external(args.data_dir, *prior_recordings(manifest_paths))
        comparison = {}
        for folder in (RESULTS_DIR, ROOT / "results_03hp"):
            old = read_json(folder / "test_metrics.json")
            if old["class_order"] != list(CLASS_NAMES):
                raise ValueError(f"Unexpected class order in {folder}")
            comparison[folder.name] = {
                "reported_four_class_accuracy": old["test_accuracy"],
                "reported_four_class_macro_f1": old["classification_report"][
                    "macro avg"
                ]["f1-score"],
                "fault_only": fault_scores(old["confusion_matrix"]),
            }
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    tf = configure_tensorflow(metadata["seed"])
    model = build_model(tf)
    model.optimizer.build(model.trainable_variables)
    model.load_weights(model_dir / "model.weights.h5")
    summaries, windows = evaluate_recordings(model, records, metadata)
    matrices = {}
    for level, rows in (("window", windows), ("recording", summaries)):
        matrix = confusion_matrix(
            [CLASS_NAMES.index(row["actual_class"]) for row in rows],
            [CLASS_NAMES.index(row["predicted_class"]) for row in rows],
            labels=ALL_LABELS,
        )
        matrices[level] = fault_scores(matrix)

    result = {
        "model_dir": str(model_dir),
        "official_dataset_table": OFFICIAL_TABLE,
        "checked_manifests": [str(path) for path in manifest_paths],
        "true_class_order": list(CLASS_NAMES[1:]),
        "prediction_class_order": list(CLASS_NAMES),
        "macro_f1_scope": "Three fault classes with ground truth. Normal predictions count as errors.",
        "window_metrics": matrices["window"],
        "recording_metrics": {
            **{
                key: value
                for key, value in matrices["recording"].items()
                if key != "windows"
            },
            "recordings": len(summaries),
        },
        "previous_experiments": comparison,
    }
    output.mkdir(parents=True)
    (output / "external_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    for filename, rows in (("recordings.csv", summaries), ("windows.csv", windows)):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, (level, scores) in zip(axes, matrices.items()):
        matrix = np.asarray(scores["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value > matrix.max() / 2 else "black",
            )
        ax.set_xticks(ALL_LABELS, CLASS_NAMES, rotation=25, ha="right")
        ax.set_yticks(range(len(FAULT_LABELS)), CLASS_NAMES[1:])
        ax.set(
            xlabel="Predicted class",
            ylabel="Actual fault class",
            title=f"{level.title()} counts",
        )
        print(
            f"{level.title()} accuracy {scores['accuracy']:.2%}, fault macro F1 {scores['macro_f1']:.4f}"
        )
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved external results to {output}")


if __name__ == "__main__":
    main()
