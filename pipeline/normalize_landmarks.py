#!/usr/bin/env python3
"""Normalize ordered MediaPipe hand-landmark sequences for ASL recognition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


LANDMARK_FRAME_SHAPE = (2, 21, 3)  # (left/right hand, 21 landmarks, x/y/z)
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
WRIST_POSITION_INDEX = LANDMARK_FRAME_SHAPE[1]
DEFAULT_EPS = 1e-6
PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def validate_epsilon(eps: float) -> float:
    with np.errstate(over="ignore", under="ignore"):
        floor = np.float32(eps)
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError(f"eps must be finite and positive in float32, got {eps}")
    return float(floor)


def normalize_sequence(
    sequence: np.ndarray, eps: float = DEFAULT_EPS, *, aspect_ratio: float = 1.0
) -> np.ndarray:
    """Convert (T, 2, 21, 3) landmarks to (T, 2, 22, 3) float32 features.

    Features 0 through 20 store the wrist-centered shape, scaled by that hand's
    median palm length. Feature 21 stores the wrist's displacement from the
    mean of the wrists detected in the first valid frame, scaled by the median
    palm length across both hands. The shared origin and scale preserve motion
    across frames and the relative position of the two hands.

    A hand slot with any non-finite landmark is represented entirely by NaNs.
    Pass frame height divided by frame width to express x, y and z in the same units.
    """
    eps = validate_epsilon(eps)
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
        raise ValueError("Aspect ratio must be finite and positive")

    arr = np.asarray(sequence)
    if arr.ndim != 4 or arr.shape[1:] != LANDMARK_FRAME_SHAPE:
        raise ValueError(
            f"Expected shape (frames, 2, 21, 3), got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("Cannot normalize an empty sequence with 0 frames.")

    landmarks = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(landmarks).all(axis=(2, 3))
    normalized = np.full(
        (arr.shape[0], 2, WRIST_POSITION_INDEX + 1, 3), np.nan, dtype=np.float32
    )
    if not valid.any():
        return normalized

    frame_indices, hand_indices = np.nonzero(valid)
    detected = landmarks[valid]
    detected[..., 1] *= aspect_ratio
    wrists = detected[:, WRIST_INDEX]
    centered = detected - wrists[:, None, :]
    palm_lengths = np.linalg.norm(centered[:, MIDDLE_MCP_INDEX], axis=-1)
    origin = wrists[frame_indices == frame_indices[0]].mean(axis=0)
    shared_scale = max(float(np.median(palm_lengths)), eps)
    normalized[valid, WRIST_POSITION_INDEX] = (wrists - origin) / shared_scale

    for hand_idx in range(LANDMARK_FRAME_SHAPE[0]):
        detected_hand = hand_indices == hand_idx
        if detected_hand.any():
            hand_scale = max(float(np.median(palm_lengths[detected_hand])), eps)
            normalized[valid[:, hand_idx], hand_idx, :WRIST_POSITION_INDEX] = (
                centered[detected_hand] / hand_scale
            )

    return normalized


def normalize_file(
    input_path: Path, output_path: Path, eps: float = DEFAULT_EPS, *, aspect_ratio: float = 1.0
) -> tuple[tuple[int, ...], int, int]:
    """Load one .npy landmark sequence, normalize it, and save to output_path."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite input file in place.")

    sequence = np.load(input_path, allow_pickle=False)
    normalized = normalize_sequence(sequence, eps=eps, aspect_ratio=aspect_ratio)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, normalized, allow_pickle=False)

    left_valid = int(np.isfinite(normalized[:, 0]).all(axis=(1, 2)).sum())
    right_valid = int(np.isfinite(normalized[:, 1]).all(axis=(1, 2)).sum())
    return normalized.shape, left_valid, right_valid


def video_aspect_ratio(path: Path) -> float:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read frame dimensions from {path}")
        height, width = frame.shape[:2]
        return height / width
    finally:
        capture.release()


def normalize_dataset(
    input_root: Path, output_root: Path, eps: float = DEFAULT_EPS,
    *, videos: Path | None = None,
) -> tuple[int, int]:
    """Mirror a dataset, correcting frame geometry when source videos are provided."""
    eps = validate_epsilon(eps)
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")
    resolved_input = input_root.resolve()
    resolved_output = output_root.resolve()
    if (
        resolved_output.is_relative_to(resolved_input)
        or resolved_input.is_relative_to(resolved_output)
    ):
        raise ValueError("Input and output directories must not overlap.")

    output_root.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(path for path in input_root.rglob("*.npy") if path.is_file())
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {input_root}")

    video_paths = {}
    if videos is not None:
        for video in videos.rglob("*"):
            if video.is_file() and video.suffix.lower() in VIDEO_EXTENSIONS:
                key = video.relative_to(videos).with_suffix(".npy")
                if key in video_paths:
                    raise ValueError(f"Multiple source videos match {key} in {videos}")
                video_paths[key] = video

    succeeded = 0
    failed = 0

    for input_path in npy_files:
        relative_path = input_path.relative_to(input_root)
        output_path = output_root / relative_path
        try:
            aspect_ratio = 1.0
            if videos is not None:
                video = video_paths.get(relative_path)
                if video is None:
                    raise FileNotFoundError(f"No source video matches {relative_path} in {videos}")
                aspect_ratio = video_aspect_ratio(video)
            shape, left_valid, right_valid = normalize_file(
                input_path, output_path, eps=eps, aspect_ratio=aspect_ratio
            )
            print(
                f"OK   {relative_path.as_posix()} -> shape={shape}, "
                f"valid frames (L={left_valid}, R={right_valid})"
            )
            succeeded += 1
        except Exception as error:
            print(f"FAIL {relative_path.as_posix()}: {error}")
            failed += 1

    return succeeded, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize MediaPipe hand-landmark .npy sequences."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_DIR / "processed",
        help="Folder containing processed .npy sequences (default: processed/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "normalized",
        help="Destination folder for normalized .npy files (default: normalized/)",
    )
    parser.add_argument(
        "--videos", type=Path,
        help="Source video directory for aspect correction (defaults to data/ for processed/)",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help="Minimum scale floor to avoid division by zero (default: 1e-6)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    videos = args.videos
    if videos is None and args.input.resolve() == (PROJECT_DIR / "processed").resolve():
        videos = PROJECT_DIR / "data"
    try:
        succeeded, failed = normalize_dataset(args.input, args.output, eps=args.eps, videos=videos)
    except (OSError, ValueError) as error:
        print(f"Normalization failed: {error}", file=sys.stderr)
        return 1
    print(f"Finished: {succeeded} normalized, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
