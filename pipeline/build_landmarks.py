#!/usr/bin/env python3
"""Convert labeled ASL videos into ordered MediaPipe hand-landmark arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
LANDMARK_SHAPE = (2, 21, 3)  # left/right hand, 21 landmarks, x/y/z


def extract_video(video_path: Path, hands: object) -> np.ndarray:
    """Return an array shaped (frames, 2, 21, 3), preserving frame order."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = hands.detect(image)
            frame = np.full(LANDMARK_SHAPE, np.nan, dtype=np.float32)

            if result.hand_landmarks and result.handedness:
                for landmarks, handedness in zip(
                    result.hand_landmarks, result.handedness
                ):
                    label = handedness[0].category_name.lower()
                    hand_index = 0 if label == "left" else 1
                    frame[hand_index] = np.asarray(
                        [(point.x, point.y, point.z) for point in landmarks],
                        dtype=np.float32,
                    )

            frames.append(frame)
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No readable frames found in {video_path}")
    return np.stack(frames)


def build_dataset(input_root: Path, output_root: Path) -> tuple[int, int]:
    output_root.mkdir(parents=True, exist_ok=True)
    converted = 0
    failed = 0

    project_dir = Path(__file__).resolve().parent.parent
    model_path = project_dir / "hand_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing MediaPipe model: {model_path}")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
        for label_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
            if label_dir.resolve() == output_root.resolve():
                continue
            videos = sorted(
                path
                for path in label_dir.iterdir()
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not videos:
                continue

            label_output = output_root / label_dir.name
            label_output.mkdir(parents=True, exist_ok=True)
            for video_path in videos:
                destination = label_output / f"{video_path.stem}.npy"
                try:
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
