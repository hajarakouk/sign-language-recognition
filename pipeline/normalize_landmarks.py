#!/usr/bin/env python3
"""Normalize ordered MediaPipe hand-landmark sequences for ASL recognition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


LANDMARK_FRAME_SHAPE = (2, 21, 3)  # (left/right hand, 21 landmarks, x/y/z)
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
DEFAULT_EPS = 1e-6


def normalize_sequence(
    sequence: np.ndarray, eps: float = DEFAULT_EPS
) -> np.ndarray:
    """Normalize a (T, 2, 21, 3) landmark sequence in-value without mutating input.

    Each detected hand slot (0 = left, 1 = right) is normalized independently:
      1. Wrist-centered translation per frame: subtract landmark 0 (wrist).
      2. Scale normalization per hand across the sequence: divide by the median
         Euclidean distance from landmark 0 (wrist) to landmark 9 (middle MCP)
         computed over all valid (finite) frames of that hand.

    Undetected hand slots (containing NaN/non-finite values) remain NaN so
    missing hands are never confused with a hand collapsed at the origin.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    arr = np.asarray(sequence)
    if arr.ndim != 4 or arr.shape[1:] != LANDMARK_FRAME_SHAPE:
        raise ValueError(
            f"Expected shape (frames, 2, 21, 3), got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("Cannot normalize an empty sequence with 0 frames.")

    normalized = np.array(arr, dtype=np.float32, copy=True)

    for hand_idx in range(LANDMARK_FRAME_SHAPE[0]):
        hand_seq = normalized[:, hand_idx]  # shape: (T, 21, 3)
        valid_mask = np.isfinite(hand_seq).all(axis=(1, 2))

        # Keep any frame with missing/non-finite landmarks for this hand as NaN.
        if not valid_mask.all():
            hand_seq[~valid_mask] = np.nan

        if not valid_mask.any():
            continue

        valid_frames = hand_seq[valid_mask]  # shape: (N_valid, 21, 3)

        # 1. Wrist-centered translation: normalized_point = point - wrist.
        wrist = valid_frames[:, WRIST_INDEX : WRIST_INDEX + 1, :]
        centered = valid_frames - wrist

        # 2. Scale normalization using the median palm length (wrist -> MCP 9).
        palm_vectors = centered[:, MIDDLE_MCP_INDEX, :]
        palm_lengths = np.linalg.norm(palm_vectors, axis=-1)
        median_scale = float(np.median(palm_lengths))
        safe_scale = np.float32(max(median_scale, eps))

        hand_seq[valid_mask] = centered / safe_scale

    return normalized


def normalize_file(
    input_path: Path, output_path: Path, eps: float = DEFAULT_EPS
) -> tuple[tuple[int, ...], int, int]:
    """Load one .npy landmark sequence, normalize it, and save to output_path."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite input file in place.")

    sequence = np.load(input_path, allow_pickle=False)
    normalized = normalize_sequence(sequence, eps=eps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, normalized, allow_pickle=False)

    left_valid = int(np.isfinite(normalized[:, 0]).all(axis=(1, 2)).sum())
    right_valid = int(np.isfinite(normalized[:, 1]).all(axis=(1, 2)).sum())
    return normalized.shape, left_valid, right_valid


def normalize_dataset(
    input_root: Path, output_root: Path, eps: float = DEFAULT_EPS
) -> tuple[int, int]:
    """Normalize all .npy sequences in input_root and mirror structure in output_root."""
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")
    if input_root.resolve() == output_root.resolve():
        raise ValueError("Input and output directories must be different.")

    output_root.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(path for path in input_root.rglob("*.npy") if path.is_file())
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {input_root}")

    succeeded = 0
    failed = 0

    for input_path in npy_files:
        relative_path = input_path.relative_to(input_root)
        output_path = output_root / relative_path
        try:
            shape, left_valid, right_valid = normalize_file(
                input_path, output_path, eps=eps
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
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Normalize MediaPipe hand-landmark .npy sequences."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "processed",
        help="Folder containing processed .npy sequences (default: processed/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "normalized",
        help="Destination folder for normalized .npy files (default: normalized/)",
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
    succeeded, failed = normalize_dataset(
        args.input.resolve(), args.output.resolve(), eps=args.eps
    )
    print(f"Finished: {succeeded} normalized, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
