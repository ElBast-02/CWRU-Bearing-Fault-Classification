"""Validate a Model 3 partition, train the baseline, and score development tests."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

from dataset import (
    CLASS_NAMES,
    RESULTS_DIR,
    ROOT,
    WINDOW_SIZE,
    make_windows,
    manifest,
    normalize,
)
from development_compare import validation_scores, write_json
from experiment4 import FINAL_GROUPS, development_records
from external_test import load_external, read_json
from train import BATCH_SIZE, build_model, configure_tensorflow, train_and_save

LOAD_SPLITS = {"train": (0, 1), "validation": (2,), "load_test": (3,)}
SIZES = (0.007, 0.014, 0.021)
OUTER_007 = ((3, 3, (144, 145, 146, 147)), (3, 12, (156, 158, 159, 160)))
MODEL3_DIR = ROOT / "results_model3"
PLAN_PATH = ROOT / "model3_partition.json"


def prepare():
    records = development_records()
    pool = records["train"] + records["validation"]

    def append(data_dir, groups, diameter):
        pool.extend(
            load_external(
                data_dir,
                {r.metadata["file"] for r in pool},
                {r.metadata["signal_sha256"] for r in pool},
                groups,
                diameter,
            )
        )

    append(ROOT / "data" / "final_021", FINAL_GROUPS, 0.021)
    extra_dir = ROOT / "data" / "model3_outer_007"
    optional_names = {
        f"{recording_id}.mat" for _, _, ids in OUTER_007 for recording_id in ids
    }
    if optional_names <= {path.name for path in extra_dir.glob("*.mat")}:
        append(extra_dir, OUTER_007, 0.007)

    split_by_load = {
        load: split for split, loads in LOAD_SPLITS.items() for load in loads
    }
    partitions = {split: [] for split in (*LOAD_SPLITS, "position_test")}
    paths = [
        path
        for directory in ("raw", "external_014", "final_021", "model3_outer_007")
        for path in (ROOT / "data" / directory).glob("*.mat")
    ]
    data_paths = {path.name: path for path in paths}
    if len(data_paths) != len(paths):
        raise ValueError("Repeated MATLAB filename across source directories.")
    seen_file_hashes = set()
    for record in pool:
        item = record.metadata
        with data_paths[item["file"]].open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest in seen_file_hashes:
            raise ValueError(f"Duplicate MATLAB file contents: {item['file']}")
        seen_file_hashes.add(digest)
        item["file_sha256"] = digest
        item["condition"] = [
            item["label"],
            item["defect_inches"],
            item["outer_race_position_clock"],
        ]
        item["split"] = (
            "position_test"
            if item["outer_race_position_clock"] == 12
            else split_by_load[item["load_hp"]]
        )
        partitions[item["split"]].append(record)

    expected = {(0, None)} | {(label, size) for label in (1, 2, 3) for size in SIZES}
    for split in LOAD_SPLITS:
        if {
            (r.metadata["label"], r.metadata["defect_inches"])
            for r in partitions[split]
        } != expected:
            raise ValueError(f"Missing class or diameter coverage in {split}.")
    fit_conditions = {
        tuple(r.metadata["condition"])
        for split in LOAD_SPLITS
        for r in partitions[split]
    }
    reserved = {tuple(r.metadata["condition"]) for r in partitions["position_test"]}
    if not reserved or reserved & fit_conditions:
        raise ValueError("Outer-race position conditions overlap.")
    if {r.metadata["outer_race_position_clock"] for r in partitions["train"]} != {
        None,
        3,
        6,
    }:
        raise ValueError(
            "Training must include both 3 and 6 o'clock outer-race conditions."
        )
    return partitions


def plan_data(partitions):
    return {
        "protocol": "CWRU development only. All 12 o'clock groups held out by condition; remaining groups split by load.",
        "load_splits_hp": {split: list(loads) for split, loads in LOAD_SPLITS.items()},
        "summary": {
            split: {
                CLASS_NAMES[label]: {
                    "recordings": sum(r.metadata["label"] == label for r in group),
                    "windows": sum(
                        r.metadata["windows"]
                        for r in group
                        if r.metadata["label"] == label
                    ),
                }
                for label in range(len(CLASS_NAMES))
            }
            for split, group in partitions.items()
        },
        "recordings": manifest(partitions),
    }


def score(model, run, records):
    features, labels = make_windows(records)
    probabilities = model.predict(
        normalize(features, run["mean"], run["std"]), batch_size=BATCH_SIZE, verbose=0
    )
    result = validation_scores(
        probabilities, labels, records, sorted(set(labels.tolist()))
    )
    result["macro_f1_classes"] = [
        CLASS_NAMES[label] for label in sorted(set(labels.tolist()))
    ]
    result["files"] = [record.metadata["file"] for record in records]
    return result


def compare(partitions, output):
    folders = {
        "Model 1": RESULTS_DIR,
        "Model 2": ROOT / "results_model2",
        "Model 3": output,
    }
    runs = {name: read_json(folder / "run.json") for name, folder in folders.items()}
    historical_fit_hashes = {
        row["signal_sha256"]
        for name in ("Model 1", "Model 2")
        for row in runs[name]["recordings"]
        if row["split"] in {"train", "validation"}
    }
    matched = [
        r
        for r in partitions["load_test"]
        if r.metadata["signal_sha256"] not in historical_fit_hashes
    ]
    if {r.metadata["label"] for r in matched} != {1, 2, 3}:
        raise ValueError(
            "The matched historical comparison requires all three fault classes."
        )
    common = {
        "matched_load_test": matched,
        "position_test": partitions["position_test"],
    }
    results = {}
    for name, folder in folders.items():
        run = runs[name]
        if run["window_size"] != WINDOW_SIZE or run["class_names"] != list(CLASS_NAMES):
            raise ValueError(f"Unexpected checkpoint metadata for {name}.")
        tf = configure_tensorflow(run["seed"])
        model = build_model(tf)
        model.optimizer.build(model.trainable_variables)
        model.load_weights(folder / "model.weights.h5")
        sets = dict(common)
        if name == "Model 3":
            sets.update({key: partitions[key] for key in ("validation", "load_test")})
        results[name] = {
            split: score(model, run, records) for split, records in sets.items()
        }
    return {
        "class_order": list(CLASS_NAMES),
        "scope": "Development comparisons only; 0.021-inch recordings previously evaluated.",
        "matched_load_test": "Excludes recordings used for fitting or validation by either historical checkpoint.",
        "macro_f1": "Averages only classes with true examples. Confusion matrices retain all four rows and columns.",
        "models": results,
    }


def save_confusion_plot(comparison, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    models = comparison["models"]
    panels = [(name, "matched_load_test", "Matched load test") for name in models] + [
        (name, "position_test", "12 o'clock position test") for name in models
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (name, split, title) in zip(axes.flat, panels):
        matrix = np.asarray(models[name][split]["windows"]["confusion_matrix"])
        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30
        )
        ax.set_title(f"{name} · {title}")
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train", "evaluate"))
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODEL3_DIR)
    args = parser.parse_args()
    try:
        partitions = prepare()
        plan = plan_data(partitions)
        if args.command == "plan":
            with args.plan.open("x", encoding="utf-8") as stream:
                json.dump(plan, stream, indent=2)
            print(f"Validated partition saved to {args.plan}")
            for split, group in partitions.items():
                print(split, len(group), sum(r.metadata["windows"] for r in group))
            return
        if read_json(args.plan) != plan:
            raise ValueError("Recording partition differs from the saved plan.")
        output = args.output_dir.resolve()
        if args.command == "train":
            output.mkdir(parents=True)
            train_and_save(
                partitions, output, epochs=25, seed=42, split_loads=LOAD_SPLITS
            )
            return
        if read_json(output / "run.json")["recordings"] != plan["recordings"]:
            raise ValueError("Model 3 checkpoint manifest differs from the saved plan.")
        if (output / "comparison.json").exists():
            raise ValueError("Comparison results already exist.")
        comparison = compare(partitions, output)
        save_confusion_plot(comparison, output)
        write_json(output / "comparison.json", comparison)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
