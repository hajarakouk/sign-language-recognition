#!/usr/bin/env python3
"""Convert labeled ASL videos into ordered MediaPipe hand-landmark arrays."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
LANDMARK_SHAPE = (2, 21, 3)  # left/right hand, 21 landmarks, x/y/z
MAX_TRACK_GAP = 12
HANDEDNESS_WEIGHT = 0.35
MODEL_PATH = Path(__file__).resolve().parent.parent / "hand_landmarker.task"


class HandTracks:
    """Keep two hand slots consistent when the handedness classifier flickers."""

    def __init__(self) -> None:
        self.wrists = np.zeros((2, 3))
        self.last_seen = np.full(2, -MAX_TRACK_GAP - 1)

    def assign(
        self, index: int, candidates: list[np.ndarray], right_probabilities: list[float]
    ) -> np.ndarray:
        frame = np.full(LANDMARK_SHAPE, np.nan, dtype=np.float32)
        if not candidates:
            return frame

        def assignment_cost(slots: tuple[int, ...]) -> float:
            cost = 0.0
            for candidate, right_prob, slot in zip(candidates, right_probabilities, slots):
                cost += HANDEDNESS_WEIGHT * (right_prob if slot == 0 else 1 - right_prob)
                if index - self.last_seen[slot] <= MAX_TRACK_GAP:
                    cost += float(np.linalg.norm(candidate[0] - self.wrists[slot]))
            return cost

        slots = min(permutations(range(2), len(candidates)), key=assignment_cost)
        for candidate, slot in zip(candidates, slots):
            frame[slot] = candidate
            self.wrists[slot] = candidate[0]
            self.last_seen[slot] = index
        return frame


def create_hand_landmarker() -> mp.tasks.vision.HandLandmarker:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing MediaPipe model: {MODEL_PATH}")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.45,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_video(
    video_path: Path, hands: mp.tasks.vision.HandLandmarker, *, max_frames: int | None = None
) -> np.ndarray:
    """Return an array shaped (frames, 2, 21, 3), preserving frame order."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not open {video_path}")

    frames: list[np.ndarray] = []
    tracks = HandTracks()
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    last_timestamp = -1
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if max_frames is not None and len(frames) >= max_frames:
                raise ValueError(f"The video has more than {max_frames} frames")

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            index = len(frames)
            last_timestamp = max(last_timestamp + 1, round(index * 1000 / fps))
            result = hands.detect_for_video(image, last_timestamp)

            candidates = []
            right_probabilities = []
            for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                candidates.append(
                    np.asarray(
                        [(point.x, point.y, point.z) for point in landmarks], dtype=np.float32
                    )
                )
                label = handedness[0]
                right_probabilities.append(
                    label.score if label.category_name.lower() == "right" else 1 - label.score
                )
            frames.append(tracks.assign(index, candidates, right_probabilities))
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No readable frames found in {video_path}")
    return np.stack(frames)


def build_dataset(input_root: Path, output_root: Path) -> tuple[int, int]:
    output_root.mkdir(parents=True, exist_ok=True)
    converted = 0
    failed = 0

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing MediaPipe model: {MODEL_PATH}")
    for label_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        if label_dir.resolve() == output_root.resolve():
            continue
        videos = sorted(
            path for path in label_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not videos:
            continue

        label_output = output_root / label_dir.name
        label_output.mkdir(parents=True, exist_ok=True)
        for video_path in videos:
            destination = label_output / f"{video_path.stem}.npy"
            try:
                # A fresh detector resets video timestamps and tracking for each clip.
                with create_hand_landmarker() as hands:
                    sequence = extract_video(video_path, hands)
                np.save(destination, sequence, allow_pickle=False)
                detected = int(np.isfinite(sequence).any(axis=(1, 2, 3)).sum())
                print(
                    f"OK   {label_dir.name}/{video_path.name} -> "
                    f"{sequence.shape[0]} frames, hands in {detected}"
                )
                converted += 1
            except Exception as error:
                print(f"FAIL {label_dir.name}/{video_path.name}: {error}")
                failed += 1

    return converted, failed


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract ordered MediaPipe hand landmarks from labeled videos."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "data",
        help="Folder containing one subfolder per label (default: data/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "processed",
        help="Destination for .npy files (default: processed/)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    converted, failed = build_dataset(args.input.resolve(), args.output.resolve())
    print(f"Finished: {converted} converted, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
