"""Train Model 2 on two defect sizes or compare frozen models at 0.021 inch."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from dataset import (
    CLASS_NAMES,
    DATA_DIR,
    RESULTS_DIR,
    ROOT,
    WINDOW_SIZE,
    load_recordings,
)
from external_test import (
    ALL_LABELS,
    OFFICIAL_TABLE,
    evaluate_recordings,
    fault_scores,
    load_external,
    prior_recordings,
    read_json,
)
from train import build_model, configure_tensorflow, train_and_save

MODEL2_DIR = ROOT / "results_model2"
FINAL_OUTPUT = ROOT / "results_final_021"
TRAIN_LOADS = (0, 1, 3)
VALIDATION_LOADS = (2,)
FINAL_GROUPS = (
    (1, None, (209, 210, 211, 212)),
    (2, None, (222, 223, 224, 225)),
    (3, 6, (234, 235, 236, 237)),
    (3, 3, (246, 247, 248, 249)),
    (3, 12, (258, 259, 260, 261)),
)


def development_records():
    # This function has no path to the 0.021-inch files.
    original = load_recordings(DATA_DIR)
    baseline = [record for group in original.values() for record in group]
    extra = load_external(
        ROOT / "data" / "external_014",
        {record.metadata["file"] for record in baseline},
        {record.metadata["signal_sha256"] for record in baseline},
    )
    records = {"train": [], "validation": []}
    for record in baseline + extra:
        metadata = record.metadata
        metadata.setdefault("defect_inches", 0.007 if metadata["label"] else None)
        metadata.setdefault(
            "outer_race_position_clock", 6 if metadata["label"] == 3 else None
        )
        metadata["split"] = (
            "validation" if metadata["load_hp"] in VALIDATION_LOADS else "train"
        )
        records[metadata["split"]].append(record)

    if any(
        sum(record.metadata["label"] == label for record in records[split])
        != len(loads) * (2 if label else 1)
        for split, loads in (("train", TRAIN_LOADS), ("validation", VALIDATION_LOADS))
        for label in ALL_LABELS
    ):
        raise ValueError("Invalid class coverage in Model 2 development split.")
    return records


def score_rows(rows, count_key):
    matrix = confusion_matrix(
        [CLASS_NAMES.index(row["actual_class"]) for row in rows],
        [CLASS_NAMES.index(row["predicted_class"]) for row in rows],
        labels=ALL_LABELS,
    )
    scores = fault_scores(matrix)
    scores[count_key] = scores.pop("windows")
    return scores


def compare_models(data_dir, model2_dir, output_dir):
    model_dirs = {"Model 1": RESULTS_DIR, "Model 2": model2_dir}
    runs = {name: read_json(folder / "run.json") for name, folder in model_dirs.items()}
    for name, metadata in runs.items():
        if (
            metadata["class_names"] != list(CLASS_NAMES)
            or metadata["window_size"] != WINDOW_SIZE
        ):
            raise ValueError(f"Incompatible metadata for {name}.")
        if not (model_dirs[name] / "model.weights.h5").is_file():
            raise ValueError(f"Missing frozen weights for {name}.")
    if {
        (row["split"], row["defect_inches"])
        for row in runs["Model 2"]["recordings"]
        if row["label"]
    } != {
        (split, size) for split in ("train", "validation") for size in (0.007, 0.014)
    }:
        raise ValueError(
            "Model 2 must have both development defect sizes in each split."
        )

    manifests = sorted({*ROOT.rglob("run.json"), model2_dir / "run.json"})
    records = load_external(data_dir, *prior_recordings(manifests), FINAL_GROUPS, 0.021)
    result = {
        "official_dataset_table": OFFICIAL_TABLE,
        "checked_manifests": [str(path) for path in manifests],
        "true_class_order": list(CLASS_NAMES[1:]),
        "prediction_class_order": list(CLASS_NAMES),
        "macro_f1_scope": "Three fault classes with true examples. Normal predictions on faults are errors.",
        "recordings": [record.metadata for record in records],
        "models": {},
    }

    output_dir.mkdir(parents=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for column, (name, folder) in enumerate(model_dirs.items()):
        metadata = runs[name]
        tf = configure_tensorflow(metadata["seed"])
        model = build_model(tf)
        model.optimizer.build(model.trainable_variables)
        model.load_weights(folder / "model.weights.h5")
        recordings, windows = evaluate_recordings(model, records, metadata)
        window = score_rows(windows, "windows")
        recording = score_rows(recordings, "recordings")
        result["models"][name] = {
            "checkpoint": str(folder / "model.weights.h5"),
            "window_metrics": window,
            "recording_metrics": recording,
        }
        model_key = name.lower().replace(" ", "")
        for level, rows in (("recordings", recordings), ("windows", windows)):
            with (output_dir / f"{model_key}_{level}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for row, (level, scores) in enumerate(
            (("Windows", window), ("Recordings", recording))
        ):
            ax = axes[row, column]
            matrix = np.asarray(scores["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=sum(matrix[2]))
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > sum(matrix[2]) / 2 else "black",
                )
            ax.set_xticks(ALL_LABELS, CLASS_NAMES, rotation=25, ha="right")
            ax.set_yticks(range(3), CLASS_NAMES[1:])
            ax.set(
                xlabel="Predicted class",
                ylabel="Actual fault class",
                title=f"{name} · {level}",
            )
            print(
                f"{name} {level.lower()} accuracy {scores['accuracy']:.2%}, "
                f"fault macro F1 {scores['macro_f1']:.4f}"
            )

    fig.savefig(output_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    (output_dir / "comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser(
        "train", help="Train Model 2 without accessing final data"
    )
    training.add_argument("--output-dir", type=Path, default=MODEL2_DIR)
    evaluation = commands.add_parser(
        "evaluate", help="Score both saved checkpoints once frozen"
    )
    evaluation.add_argument("--model2-dir", type=Path, default=MODEL2_DIR)
    evaluation.add_argument(
        "--data-dir", type=Path, default=ROOT / "data" / "final_021"
    )
    evaluation.add_argument("--output-dir", type=Path, default=FINAL_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Choose a new --output-dir to preserve existing results.")
    try:
        if args.command == "train":
            records = development_records()
            output.mkdir(parents=True)
            train_and_save(
                records,
                output,
                epochs=25,
                seed=42,
                split_loads={"train": TRAIN_LOADS, "validation": VALIDATION_LOADS},
            )
        else:
            compare_models(args.data_dir, args.model2_dir.resolve(), output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
