"""Recognize normalized ASL landmark clips with Dynamic Time Warping."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .normalize_landmarks import LANDMARK_FRAME_SHAPE, WRIST_POSITION_INDEX


MISSING_HAND_COST = 0.45
ALIGNMENT_WINDOW = 0.15
MAX_FRAMES = 40
MAX_HAND_GAP = 3
EDGE_TRIM_FRACTION = 0.12
LANDMARK_WEIGHT = 1.0
FINGERTIP_WEIGHT = 3.0
WRIST_MOTION_WEIGHT = 0.1
WRIST_POSITION_WEIGHT = 0.05
TOTAL_FEATURE_WEIGHT = (
    LANDMARK_WEIGHT + FINGERTIP_WEIGHT + WRIST_MOTION_WEIGHT + WRIST_POSITION_WEIGHT
)
DEPTH_WEIGHT = 0.4
FINGERTIP_START, FINGERTIP_END = np.array(list(combinations((0, 4, 8, 12, 16, 20), 2))).T
PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DetectedFrames:
    features: np.ndarray
    present: np.ndarray
    fingertip_spans: np.ndarray
    wrist_motion: np.ndarray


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
    """Align dominant hands, fill brief tracking gaps and compute hand-shape features."""
    hand_count, _, coordinates = LANDMARK_FRAME_SHAPE
    frame_shape = (hand_count, WRIST_POSITION_INDEX + 1, coordinates)
    sequence = np.asarray(sequence)
    if sequence.ndim != 4 or sequence.shape[1:] != frame_shape:
        expected = ", ".join(map(str, frame_shape))
        raise ValueError(f"Expected normalized shape (frames, {expected}), got {sequence.shape}")
    if sequence.dtype.kind not in "fiu":
        raise ValueError("Normalized features must contain real numbers")

    features = sequence.astype(np.float64, copy=True)
    present = np.isfinite(features).all(axis=(2, 3))
    left_count, right_count = present.sum(axis=0)
    if right_count >= left_count:
        # Mirror the whole clip so two-handed spatial relationships stay intact.
        features = features[:, ::-1]
        features[..., 0] *= -1
        present = present[:, ::-1]

    for hand in range(hand_count):
        detected_frames = np.flatnonzero(present[:, hand])
        for start, end in zip(detected_frames[:-1], detected_frames[1:]):
            gap = end - start - 1
            if 0 < gap <= MAX_HAND_GAP:
                fractions = np.arange(1, gap + 1)[:, None, None] / (gap + 1)
                start_points = features[start, hand]
                features[start + 1 : end, hand] = (
                    start_points + fractions * (features[end, hand] - start_points)
                )
                present[start + 1 : end, hand] = True

    keep = present.any(axis=1)
    present = present[keep]
    features = features[keep]
    if len(features):
        # Downplay entry and exit motion and cap the work for long clips.
        margin = int(len(features) * EDGE_TRIM_FRACTION)
        indices = np.linspace(
            margin, len(features) - 1 - margin, min(MAX_FRAMES, len(features) - 2 * margin)
        ).round().astype(int)
        features, present = features[indices], present[indices]

    wrists = features[:, :, WRIST_POSITION_INDEX]
    wrist_motion = np.zeros_like(wrists)
    if len(features):
        # Remove the initial wrist reference, which depends on the first detection.
        wrists[present] -= np.median(wrists[present], axis=0)
        for hand in range(hand_count):
            detected_frames = np.flatnonzero(present[:, hand])
            if len(detected_frames) < 3:
                continue
            sample = np.arange(len(detected_frames))
            earlier = detected_frames[np.maximum(sample - 2, 0)]
            later = detected_frames[np.minimum(sample + 2, len(sample) - 1)]
            wrist_motion[detected_frames, hand] = (wrists[later, hand] - wrists[earlier, hand]) / 2

    features[~present] = 0.0
    spans = np.linalg.norm(features[:, :, FINGERTIP_START] - features[:, :, FINGERTIP_END], axis=-1)
    features[:, :, :WRIST_POSITION_INDEX, 2] *= DEPTH_WEIGHT
    return DetectedFrames(features, present, spans, wrist_motion)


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
        span_diff = first.fingertip_spans[:, None, hand] - second.fingertip_spans[None, :, hand]
        fingertip_distance = np.sqrt(np.mean(span_diff**2, axis=-1))
        wrist_distance = np.sqrt(squared[:, :, WRIST_POSITION_INDEX])
        motion_diff = first.wrist_motion[:, None, hand] - second.wrist_motion[None, :, hand]
        motion_distance = np.linalg.norm(motion_diff, axis=-1)
        hand_cost = (
            LANDMARK_WEIGHT * shape_distance
            + FINGERTIP_WEIGHT * fingertip_distance
            + WRIST_MOTION_WEIGHT * motion_distance
            + WRIST_POSITION_WEIGHT * wrist_distance
        ) / TOTAL_FEATURE_WEIGHT
        costs += np.where(both, hand_cost, 0.0)
        costs += MISSING_HAND_COST * (first_present ^ second_present)
        compared_hands += first_present | second_present

    return costs / compared_hands


def dtw_distance(first: DetectedFrames, second: DetectedFrames) -> float:
    """Return symmetric DTW distance, or infinity when no hand slot can be compared."""
    if not (first.present.any(axis=0) & second.present.any(axis=0)).any():
        return float("inf")

    costs = frame_costs(first, second)
    rows, columns = costs.shape
    shortest = min(rows, columns)
    # A narrow window can disconnect the endpoints when a clip is very short.
    window = max(ALIGNMENT_WINDOW, 1 / (shortest - 1)) if shortest > 1 else 1.0
    previous = [0.0] + [float("inf")] * columns
    for i, row in enumerate(costs.tolist()):
        current = [float("inf")] * (columns + 1)
        progress = i / max(rows - 1, 1)
        for j, cost in enumerate(row):
            if abs(progress - j / max(columns - 1, 1)) > window:
                continue
            # A diagonal step consumes two frames, while other steps consume one.
            current[j + 1] = min(
                previous[j] + 2 * cost, previous[j + 1] + cost, current[j] + cost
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
    return _predict_frames(prepare_sequence(sequence), templates, max_distance=max_distance)


def _predict_frames(
    frames: DetectedFrames, templates: list[Template], *, max_distance: float | None = None
) -> Prediction:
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


def print_evaluation(
    queries: list[Template], predictions: list[Prediction], title: str
) -> None:
    totals = Counter(item.label for item in queries)
    correct = Counter()
    confusions = Counter()
    for item, prediction in zip(queries, predictions):
        if item.label == prediction.label:
            correct[item.label] += 1
        else:
            confusions[item.label, prediction.label] += 1

    hits = sum(correct.values())
    print(f"{title}: {hits}/{len(queries)} ({hits / len(queries):.1%})")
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
    evaluate = commands.add_parser("evaluate", help="Evaluate the recognizer")
    evaluate.add_argument(
        "--queries", type=Path,
        help="Separate labeled evaluation directory (default: leave one template out at a time)",
    )
    args = parser.parse_args()

    try:
        templates = load_templates(args.dataset)
        if args.command == "evaluate":
            if args.queries is None:
                print_evaluation(templates, leave_one_out(templates), "Leave-one-clip-out accuracy")
            else:
                queries = load_templates(args.queries)
                predictions = [
                    _predict_frames(query.frames, [item for item in templates if item.path != query.path])
                    for query in queries
                ]
                print_evaluation(queries, predictions, "Holdout accuracy")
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
