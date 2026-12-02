import unittest
from pathlib import Path

import numpy as np

from pipeline.normalize_landmarks import WRIST_POSITION_INDEX
from pipeline.recognize_dtw import (
    Template,
    dtw_distance,
    leave_one_out,
    prepare_sequence,
    recognize,
)


def wrist_clip(positions: list[float], hand: int = 0) -> np.ndarray:
    clip = np.full((len(positions), 2, 22, 3), np.nan, dtype=np.float32)
    clip[:, hand] = 0
    clip[:, hand, WRIST_POSITION_INDEX, 0] = positions
    return clip


class RecognizeDtwTests(unittest.TestCase):
    def test_aligns_repeated_frames_and_detects_motion_changes(self) -> None:
        first = prepare_sequence(wrist_clip([0, 1, 2]))
        stretched = prepare_sequence(wrist_clip([0, 0, 1, 1, 2, 2]))
        changed = prepare_sequence(wrist_clip([0, 0, 0]))
        self.assertEqual(dtw_distance(first, first), 0.0)
        self.assertLess(dtw_distance(first, stretched), dtw_distance(first, changed))
        self.assertGreater(dtw_distance(first, changed), 0.0)
        self.assertEqual(dtw_distance(first, changed), dtw_distance(changed, first))

    def test_detects_hand_shape_changes(self) -> None:
        first = wrist_clip([0])
        changed = first.copy()
        changed[0, 0, 8, 1] = 1.0
        self.assertGreater(dtw_distance(prepare_sequence(first), prepare_sequence(changed)), 0.0)

    def test_missing_detections_do_not_count_as_matches(self) -> None:
        clip = wrist_clip([0, 1])
        first = prepare_sequence(clip)
        no_hand = np.full((1, 2, 22, 3), np.nan)
        with_leading_gap = np.concatenate([no_hand, clip])
        self.assertEqual(dtw_distance(first, prepare_sequence(with_leading_gap)), 0.0)
        with_short_gap = np.concatenate([clip[:1], no_hand, clip[1:]])
        self.assertEqual(
            dtw_distance(prepare_sequence(wrist_clip([0, 0.5, 1])), prepare_sequence(with_short_gap)),
            0.0,
        )
        two_hands = clip.copy()
        two_hands[:, 1] = 0
        self.assertGreater(dtw_distance(first, prepare_sequence(two_hands)), 0.0)
        other_hand = prepare_sequence(wrist_clip([0, -1], hand=1))
        self.assertEqual(dtw_distance(first, other_hand), 0.0)

    def test_short_sequence_can_align_to_a_longer_one(self) -> None:
        first = prepare_sequence(wrist_clip([0, 1]))
        second = prepare_sequence(wrist_clip([0] * 8 + [1] * 8))
        self.assertTrue(np.isfinite(dtw_distance(first, second)))

    def test_predicts_nearest_sign_and_applies_cutoff(self) -> None:
        templates = [
            Template(Path("still.npy"), "still", prepare_sequence(wrist_clip([0, 0]))),
            Template(Path("moving.npy"), "moving", prepare_sequence(wrist_clip([0, 2]))),
        ]
        query = wrist_clip([0, 1.75])
        result = recognize(query, templates)
        self.assertEqual(result.label, "moving")
        self.assertEqual(recognize(query, templates, max_distance=result.distance), result)
        self.assertEqual(recognize(query, templates, max_distance=0).label, "unknown")
        missing = np.full_like(query, np.nan)
        self.assertEqual(recognize(missing, templates).label, "unknown")

    def test_evaluation_excludes_each_held_out_clip(self) -> None:
        frames = prepare_sequence(wrist_clip([0, 1]))
        templates = [Template(Path(f"{label}.npy"), label, frames) for label in ("a", "b")]
        self.assertEqual([result.label for result in leave_one_out(templates)], ["b", "a"])
