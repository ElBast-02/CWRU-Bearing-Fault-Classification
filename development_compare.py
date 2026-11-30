"""Compare normalization and class-balanced sampling on development recordings."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from dataset import CLASS_NAMES, ROOT, WINDOW_SIZE, make_windows, manifest, normalize
from experiment4 import development_records
from train import BATCH_SIZE, build_model, configure_tensorflow, save_curves

LABELS = list(range(len(CLASS_NAMES)))
SEED = 42


def preprocess(features, settings):
    if settings["method"] == "global":
        return normalize(features, settings["mean"], settings["std"])
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True)
    normalized = ((features - mean) / np.maximum(std, settings["std_floor"])).astype(
        np.float32
    )
    if not np.isfinite(normalized).all():
        raise ValueError("Per-window normalization produced non-finite samples.")
    return normalized


def balanced_indices(labels):
    rng = np.random.default_rng(SEED)
    per_class = (len(labels) + len(LABELS) - 1) // len(LABELS)
    groups = []
    for label in LABELS:
        available = np.flatnonzero(labels == label)
        if len(available) < per_class:
            extra = rng.choice(available, per_class - len(available), replace=True)
            groups.append(np.concatenate((available, extra)))
        else:
            groups.append(rng.choice(available, per_class, replace=False))
    return np.sort(np.concatenate(groups))


def audit(records):
    report = {}
    for split, group in records.items():
        conditions = {}
        for record in group:
            item = record.metadata
            condition = (
                item["label"],
                item["defect_inches"],
                item["outer_race_position_clock"],
                item["source_rate_hz"],
            )
            entry = conditions.setdefault(
                condition,
                {
                    "class": CLASS_NAMES[item["label"]],
                    "defect_inches": item["defect_inches"],
                    "outer_race_position_clock": item["outer_race_position_clock"],
                    "source_rate_hz": item["source_rate_hz"],
                    "recordings": [],
                    "windows": 0,
                },
            )
            entry["recordings"].append(item["file"])
            entry["windows"] += item["windows"]
        report[split] = list(conditions.values())
    return report


def metrics(truth, predictions, supported_labels=LABELS):
    return {
        "count": len(truth),
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(
            f1_score(
                truth,
                predictions,
                labels=supported_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "recall": dict(
            zip(
                (CLASS_NAMES[label] for label in supported_labels),
                recall_score(
                    truth,
                    predictions,
                    labels=supported_labels,
                    average=None,
                    zero_division=0,
                ).tolist(),
            )
        ),
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=LABELS
        ).tolist(),
    }


def validation_scores(probabilities, labels, records, supported_labels=LABELS):
    predicted = probabilities.argmax(axis=1)
    start = 0
    predictions = []
    for record in records:
        item = record.metadata
        stop = start + item["windows"]
        scores = probabilities[start:stop].mean(axis=0)
        label = int(scores.argmax())
        predictions.append(
            {
                "file": item["file"],
                "actual_label": item["label"],
                "predicted_label": label,
                "confidence": float(scores[label]),
            }
        )
        start = stop
    if start != len(labels):
        raise ValueError("Recording metadata does not cover validation windows.")
    return {
        "windows": metrics(labels, predicted, supported_labels),
        "recordings": metrics(
            [r["actual_label"] for r in predictions],
            [r["predicted_label"] for r in predictions],
            supported_labels,
        ),
        "recording_predictions": predictions,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results_development_comparison"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Choose a new output directory to preserve existing results.")

    records = development_records()
    output.mkdir(parents=True)
    write_json(
        output / "audit.json",
        {
            "conditions": audit(records),
            "recordings": manifest(records),
            "condition_definition": "Class, defect diameter and outer-race position; physical bearing IDs unavailable.",
            "coverage_limit": "Only centered 6 o'clock local development recordings for outer-race faults.",
            "sampling_limit": "Normal was acquired at 48 kHz; faults at 12 kHz. Model input is 12 kHz.",
            "confounding_limit": "Training and validation share nominal fault conditions and rig; load and speed vary together.",
        },
    )

    x_train, y_train = make_windows(records["train"])
    x_val, y_val = make_windows(records["validation"])
    methods = {
        "global": {
            "method": "global",
            "mean": float(x_train.mean()),
            "std": float(x_train.std()),
        },
        "per_window": {"method": "per_window", "axis": "time", "std_floor": 1e-8},
    }
    samplers = {
        "natural": np.arange(len(y_train)),
        "balanced": balanced_indices(y_train),
    }
    candidates = {}
    best_rank = (-1, -1)
    for method, sampler in product(methods, samplers):
        name = f"{method}_{sampler}"
        indices = samplers[sampler]
        settings = methods[method]
        train = preprocess(x_train[indices], settings)
        val = preprocess(x_val, settings)
        tf = configure_tensorflow(SEED)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = build_model(tf)
        stopper = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )
        print(f"\n{name}", flush=True)
        history = model.fit(
            train,
            y_train[indices],
            validation_data=(val, y_val),
            batch_size=BATCH_SIZE,
            epochs=25,
            shuffle=True,
            callbacks=[stopper],
            verbose=2,
        ).history
        scores = validation_scores(
            model.predict(val, batch_size=BATCH_SIZE, verbose=0),
            y_val,
            records["validation"],
        )
        counts = Counter(y_train[indices].tolist())
        candidate = {
            "normalization": settings,
            "sampling": sampler,
            "training_counts": [counts[i] for i in LABELS],
            "best_epoch": stopper.best_epoch + 1,
            "epochs_run": len(history["loss"]),
            **scores,
        }
        candidates[name] = candidate
        write_json(output / f"{name}_history.json", history)
        print(
            f"{name} window macro F1 {scores['windows']['macro_f1']:.4f}, "
            f"recording macro F1 {scores['recordings']['macro_f1']:.4f}",
            flush=True,
        )
        rank = (scores["recordings"]["macro_f1"], scores["windows"]["macro_f1"])
        if rank > best_rank:
            best_rank = rank
            selected = name
            model.save_weights(output / "selected.weights.h5")
            save_curves(history, output)

    write_json(
        output / "comparison.json",
        {
            "class_order": list(CLASS_NAMES),
            "seed": SEED,
            "window_size": WINDOW_SIZE,
            "selection": "Highest recording macro F1, then highest window macro F1; exact ties favor first listed (baseline first).",
            "selected": selected,
            "candidates": candidates,
        },
    )
    write_json(
        output / "run.json",
        {
            "class_names": list(CLASS_NAMES),
            "window_size": WINDOW_SIZE,
            "seed": SEED,
            "selected": selected,
            "weights_file": "selected.weights.h5",
            "normalization": candidates[selected]["normalization"],
            "recordings": manifest(records),
        },
    )
    print(f"Selected {selected}. Saved results in {output}")


if __name__ == "__main__":
    main()
