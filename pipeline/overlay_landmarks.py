"""Draw saved hand landmarks over their original video for inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .normalize_landmarks import LANDMARK_FRAME_SHAPE


HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
HAND_STYLES = (("Left", (100, 255, 110)), ("Right", (90, 210, 255)))


def draw_frame(image: np.ndarray, landmarks: np.ndarray, index: int) -> None:
    height, width = image.shape[:2]
    detected = []
    for hand, (label, color) in zip(landmarks, HAND_STYLES):
        if not np.isfinite(hand).all():
            continue
        detected.append(label)
        points = np.rint(hand[:, :2] * (width, height)).astype(np.int32)
        for first, second in HAND_EDGES:
            cv2.line(image, points[first], points[second], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)
    status = " + ".join(detected) if detected else "No hand detected"
    text = f"Frame {index + 1} | {status}"
    cv2.putText(image, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(image, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


def write_overlay(video: Path, landmarks: np.ndarray, output: Path) -> None:
    if landmarks.ndim != 4 or landmarks.shape[1:] != LANDMARK_FRAME_SHAPE or not len(landmarks):
        raise ValueError("Expected a nonempty raw (frames, 2, 21, 3) landmark sequence")
    if output.resolve() == video.resolve():
        raise ValueError("Output must use a different path from the source video")

    capture = cv2.VideoCapture(str(video))
    writer = None
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate for {video}")
        output.parent.mkdir(parents=True, exist_ok=True)
        for index, points in enumerate(landmarks):
            ok, image = capture.read()
            if not ok:
                raise ValueError("Video has fewer frames than the landmark sequence")
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise OSError(f"Could not create {output}")
            draw_frame(image, points, index)
            writer.write(image)
        if capture.read()[0]:
            raise ValueError("Video has more frames than the landmark sequence")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("landmarks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        write_overlay(args.video, np.load(args.landmarks, allow_pickle=False), args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
