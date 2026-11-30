"""Load and validate CWRU recordings by motor load."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
WINDOW_SIZE = 2048
CLASS_NAMES = ("Normal", "Inner Race Fault", "Ball Fault", "Outer Race Fault")
FIRST_IDS = (97, 105, 118, 130)
SPLIT_LOADS = {"train": (0, 1), "validation": (2,), "test": (3,)}


def validate_split_loads(split_loads):
    if set(split_loads) != set(SPLIT_LOADS):
        raise ValueError("Provide training, validation, and test motor loads.")
    groups = {split: tuple(split_loads[split]) for split in SPLIT_LOADS}
    loads = [load for group in groups.values() for load in group]
    if (
        any(not group for group in groups.values())
        or any(type(load) is not int for load in loads)
        or sorted(loads) != list(range(4))
    ):
        raise ValueError(
            "Assign each motor load (0, 1, 2, 3 HP) exactly once across three nonempty splits."
        )
    return {split: tuple(sorted(group)) for split, group in groups.items()}


def add_split_arguments(parser):
    for split, default in SPLIT_LOADS.items():
        parser.add_argument(
            f"--{split}-loads",
            type=int,
            nargs="+",
            choices=range(4),
            default=default,
            help=f"Motor loads in HP (default: {' '.join(map(str, default))})",
        )


def split_from_arguments(parser, args):
    try:
        return validate_split_loads(
            {split: getattr(args, f"{split}_loads") for split in SPLIT_LOADS}
        )
    except ValueError as exc:
        parser.error(str(exc))


@dataclass
class Recording:
    metadata: dict
    signal: np.ndarray


def load_recordings(data_dir, split_loads=SPLIT_LOADS):
    """Assign every recording to its load-based split before making windows."""
    split_loads = validate_split_loads(split_loads)
    expected = {f"{first + load}.mat" for first in FIRST_IDS for load in range(4)}
    found = {path.name for path in data_dir.glob("*.mat")}
    if expected != found:
        raise ValueError(
            f"{data_dir}: missing {sorted(expected - found)}, "
            f"unexpected {sorted(found - expected)}"
        )

    records = {}
    seen_paths = set()
    seen_signals = {}
    for split, loads in split_loads.items():
        records[split] = []
        for label, first in enumerate(FIRST_IDS):
            for load in loads:
                recording_id = first + load
                path = data_dir / f"{recording_id}.mat"
                resolved = path.resolve()
                if resolved in seen_paths:
                    raise ValueError(f"Repeated recording path: {path}")
                seen_paths.add(resolved)
                channel = f"X{recording_id:03d}_DE_time"
                try:
                    values = loadmat(path, variable_names=[channel])[channel]
                except (OSError, ValueError, KeyError, NotImplementedError) as exc:
                    raise ValueError(
                        f"{path}: cannot read drive-end channel {channel}"
                    ) from exc
                if (
                    values.ndim != 2
                    or 1 not in values.shape
                    or values.dtype.kind not in "fiu"
                ):
                    raise ValueError(
                        f"{path}: expected a real numeric vector in {channel}"
                    )
                signal = values.ravel().astype("<f8")
                if (
                    not np.isfinite(signal).all()
                    or not signal.size
                    or np.ptp(signal) == 0
                ):
                    raise ValueError(f"{path}: empty, non-finite or constant signal")
                digest = sha256(signal.tobytes()).hexdigest()
                if digest in seen_signals:
                    raise ValueError(
                        f"Duplicate drive-end signals: {seen_signals[digest]} and {path}"
                    )
                seen_signals[digest] = path
                raw_samples = signal.size
                source_rate = 48000 if label == 0 else 12000
                if source_rate == 48000:
                    signal = resample_poly(signal, up=1, down=4)
                windows = signal.size // WINDOW_SIZE
                if windows == 0 or not np.isfinite(signal).all():
                    raise ValueError(
                        f"{path}: expected at least one finite full window"
                    )
                records[split].append(
                    Recording(
                        {
                            "file": path.name,
                            "split": split,
                            "load_hp": load,
                            "label": label,
                            "class_name": CLASS_NAMES[label],
                            "channel": channel,
                            "source_rate_hz": source_rate,
                            "raw_samples": raw_samples,
                            "resampled_samples": signal.size,
                            "windows": windows,
                            "discarded_samples": signal.size % WINDOW_SIZE,
                            "signal_sha256": digest,
                        },
                        signal,
                    )
                )

    for split, group in records.items():
        actual = {(r.metadata["label"], r.metadata["load_hp"]) for r in group}
        expected_pairs = {
            (label, load)
            for label in range(len(CLASS_NAMES))
            for load in split_loads[split]
        }
        if actual != expected_pairs or len(group) != len(expected_pairs):
            raise ValueError(f"Incorrect class/load coverage in {split}")
    return records


def manifest(records):
    return [record.metadata for group in records.values() for record in group]


def make_windows(records):
    features = []
    labels = []
    for record in records:
        count = record.metadata["windows"]
        features.append(
            record.signal[: count * WINDOW_SIZE].reshape(count, WINDOW_SIZE, 1)
        )
        labels.extend([record.metadata["label"]] * count)
    return np.concatenate(features), np.asarray(labels, dtype=np.int32)


def normalize(features, mean, std):
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training normalization statistics")
    normalized = ((features - mean) / std).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalization produced non-finite samples")
    return normalized


def print_summary(records):
    for split, group in records.items():
        counts = [
            sum(r.metadata["windows"] for r in group if r.metadata["label"] == label)
            for label in range(len(CLASS_NAMES))
        ]
        print(
            f"{split}: {len(group)} recordings, {sum(counts)} windows "
            f"({', '.join(f'{name}={n}' for name, n in zip(CLASS_NAMES, counts))})"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Check CWRU recordings and split integrity."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    add_split_arguments(parser)
    args = parser.parse_args()
    print_summary(load_recordings(args.data_dir, split_from_arguments(parser, args)))
