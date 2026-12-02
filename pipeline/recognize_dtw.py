"""Recognize normalized ASL landmark clips with Dynamic Time Warping."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .normalize_landmarks import LANDMARK_FRAME_SHAPE, WRIST_POSITION_INDEX


MISSING_HAND_COST = 1.0
PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DetectedFrames:
    features: np.ndarray
    present: np.ndarray


@dataclass(frozen=True)
class Template:
    path: Path
    label: str
    frames: DetectedFrames


@dataclass(frozen=True)
class Prediction:
    label: str
    distance: float


def prepare_sequence(sequence: np.ndarray) -> DetectedFrames:
    """Drop frames without any detected hand and retain a per-hand validity mask."""
    hand_count, _, coordinates = LANDMARK_FRAME_SHAPE
    frame_shape = (hand_count, WRIST_POSITION_INDEX + 1, coordinates)
    sequence = np.asarray(sequence)
    if sequence.ndim != 4 or sequence.shape[1:] != frame_shape:
        expected = ", ".join(map(str, frame_shape))
        raise ValueError(f"Expected normalized shape (frames, {expected}), got {sequence.shape}")
    if sequence.dtype.kind not in "fiu":
        raise ValueError("Normalized features must contain real numbers")

    present = np.isfinite(sequence).all(axis=(2, 3))
    keep = present.any(axis=1)
    present = present[keep]
    features = np.where(present[:, :, None, None], sequence[keep], 0.0)
    return DetectedFrames(features.astype(np.float64), present)


def frame_costs(first: DetectedFrames, second: DetectedFrames) -> np.ndarray:
    """Compute pairwise frame costs from hand shape, wrist position and detection masks."""
    costs = np.zeros((len(first.features), len(second.features)))
    compared_hands = np.zeros_like(costs)

    for hand in range(LANDMARK_FRAME_SHAPE[0]):
        first_present = first.present[:, hand, None]
        second_present = second.present[None, :, hand]
        both = first_present & second_present
        differences = first.features[:, None, hand] - second.features[None, :, hand]
        squared = np.sum(differences**2, axis=-1)
        shape_distance = np.sqrt(squared[:, :, :WRIST_POSITION_INDEX].mean(axis=-1))
        wrist_distance = np.sqrt(squared[:, :, WRIST_POSITION_INDEX])
        costs += np.where(both, (shape_distance + wrist_distance) / 2, 0.0)
        costs += MISSING_HAND_COST * (first_present ^ second_present)
        compared_hands += first_present | second_present

    return costs / compared_hands


def dtw_distance(first: DetectedFrames, second: DetectedFrames) -> float:
    """Return symmetric DTW distance, or infinity when no hand slot can be compared."""
    if not (first.present.any(axis=0) & second.present.any(axis=0)).any():
        return float("inf")

    costs = frame_costs(first, second)
    rows, columns = costs.shape
    previous = [0.0] + [float("inf")] * columns
    for row in costs.tolist():
        current = [float("inf")]
        for j, cost in enumerate(row):
            # A diagonal step consumes two frames, while other steps consume one.
            current.append(
                min(previous[j] + 2 * cost, previous[j + 1] + cost, current[j] + cost)
            )
        previous = current

    return previous[-1] / (rows + columns)


def load_templates(root: Path) -> list[Template]:
    """Read normalized files in ``root/<sign>/*.npy``."""
    paths = sorted(path for path in root.glob("*/*.npy") if path.is_file())
    if not paths:
        raise ValueError(f"No normalized clips found under {root}")

    templates = []
    for path in paths:
        try:
            frames = prepare_sequence(np.load(path, allow_pickle=False))
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not load template {path}: {error}") from error
        templates.append(Template(path.resolve(), path.parent.name, frames))
    return templates


def nearest_prediction(
    scores: list[tuple[float, str]], max_distance: float | None = None
) -> Prediction:
    distance, label = min(scores, default=(float("inf"), "unknown"))
    if not np.isfinite(distance) or (max_distance is not None and distance > max_distance):
        label = "unknown"
    return Prediction(label, distance)


def recognize(
    sequence: np.ndarray, templates: list[Template], *, max_distance: float | None = None
) -> Prediction:
    """Classify a normalized clip against a loaded template library."""
    if max_distance is not None and (not np.isfinite(max_distance) or max_distance < 0):
        raise ValueError("Maximum distance must be finite and nonnegative")
    frames = prepare_sequence(sequence)
    scores = [(dtw_distance(frames, item.frames), item.label) for item in templates]
    return nearest_prediction(scores, max_distance)


def leave_one_out(templates: list[Template]) -> list[Prediction]:
    """Predict each template using every other clip, computing each pair once."""
    if len(templates) < 2:
        raise ValueError("Leave-one-out evaluation requires at least two clips")
    scores: list[list[tuple[float, str]]] = [[] for _ in templates]
    for first, second in combinations(range(len(templates)), 2):
        distance = dtw_distance(templates[first].frames, templates[second].frames)
        scores[first].append((distance, templates[second].label))
        scores[second].append((distance, templates[first].label))
    return [nearest_prediction(clip_scores) for clip_scores in scores]


def print_evaluation(templates: list[Template]) -> None:
    predictions = leave_one_out(templates)
    totals = Counter(item.label for item in templates)
    correct = Counter()
    confusions = Counter()
    for item, prediction in zip(templates, predictions):
        if item.label == prediction.label:
            correct[item.label] += 1
        else:
            confusions[item.label, prediction.label] += 1

    hits = sum(correct.values())
    print(f"Leave-one-clip-out accuracy: {hits}/{len(templates)} ({hits / len(templates):.1%})")
    for label in sorted(totals):
        print(f"  {label}: {correct[label]}/{totals[label]}")
    if confusions:
        print("Most frequent confusions (actual -> predicted):")
        for (actual, predicted), count in confusions.most_common(8):
            print(f"  {actual} -> {predicted}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=PROJECT_DIR / "normalized",
        help="Normalized template directory (default: normalized/)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Classify one normalized .npy clip")
    predict.add_argument("clip", type=Path)
    predict.add_argument(
        "--max-distance", type=float,
        help="Return unknown when the best distance exceeds this value",
    )
    commands.add_parser("evaluate", help="Run leave-one-clip-out evaluation")
    args = parser.parse_args()

    try:
        templates = load_templates(args.dataset)
        if args.command == "evaluate":
            print_evaluation(templates)
        else:
            query_path = args.clip.resolve()
            candidates = [item for item in templates if item.path != query_path]
            result = recognize(
                np.load(query_path, allow_pickle=False), candidates, max_distance=args.max_distance
            )
            print(f"{result.label} (DTW distance: {result.distance:.4f})")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
