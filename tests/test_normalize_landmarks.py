"""Tests for pipeline.normalize_landmarks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.normalize_landmarks import (  # noqa: E402
    MIDDLE_MCP_INDEX,
    WRIST_INDEX,
    WRIST_POSITION_INDEX,
    normalize_dataset,
    normalize_file,
    normalize_sequence,
)


class NormalizeLandmarksTests(unittest.TestCase):
    def test_synthetic_two_hand_sequence_with_nans(self) -> None:
        # 4 frames, 2 hands, 21 landmarks, 3 coords
        seq = np.full((4, 2, 21, 3), np.nan, dtype=np.float32)

        # Left hand present on frames 0, 1, 3 with different wrist offsets and
        # wrist-to-MCP9 distances [2.0, 4.0, 6.0] -> median scale = 4.0.
        for frame_idx, scale in [(0, 2.0), (1, 4.0), (3, 6.0)]:
            wrist = np.array([10.0 + frame_idx, -5.0, 1.0], dtype=np.float32)
            hand = np.zeros((21, 3), dtype=np.float32)
            hand[:] = wrist
            hand[MIDDLE_MCP_INDEX] = wrist + np.array([scale, 0.0, 0.0], dtype=np.float32)
            hand[8] = wrist + np.array([0.0, 2.0 * scale, 0.0], dtype=np.float32)
            seq[frame_idx, 0] = hand

        # Right hand present only on frame 2 with wrist-to-MCP9 = 0.5 -> scale = 0.5.
        r_wrist = np.array([0.3, 0.7, -0.1], dtype=np.float32)
        r_hand = np.tile(r_wrist, (21, 1))
        r_hand[MIDDLE_MCP_INDEX] = r_wrist + np.array([0.0, 0.5, 0.0], dtype=np.float32)
        seq[2, 1] = r_hand

        original_copy = seq.copy()
        out = normalize_sequence(seq)

        np.testing.assert_array_equal(seq, original_copy)
        self.assertEqual(out.shape, (4, 2, 22, 3))
        self.assertEqual(out.dtype, np.float32)

        # Undetected slots remain NaN.
        self.assertTrue(np.isnan(out[2, 0]).all())
        self.assertTrue(np.isnan(out[[0, 1, 3], 1]).all())

        # Valid wrists are at origin (0, 0, 0).
        np.testing.assert_allclose(out[[0, 1, 3], 0, WRIST_INDEX], 0.0, atol=1e-6)
        np.testing.assert_allclose(out[2, 1, WRIST_INDEX], 0.0, atol=1e-6)

        # Left hand scaled by median 4.0 -> MCP9 x-coords are [0.5, 1.0, 1.5], median = 1.0.
        left_mcp9_norms = np.linalg.norm(out[[0, 1, 3], 0, MIDDLE_MCP_INDEX], axis=-1)
        np.testing.assert_allclose(left_mcp9_norms, [0.5, 1.0, 1.5], atol=1e-5)
        self.assertAlmostEqual(float(np.median(left_mcp9_norms)), 1.0, places=5)

        # Frame order preserved: landmark 8 y-coord increases monotonically [1.0, 2.0, 3.0].
        np.testing.assert_allclose(out[[0, 1, 3], 0, 8, 1], [1.0, 2.0, 3.0], atol=1e-5)

        # Right hand scaled by 0.5 -> MCP9 norm is 1.0.
        right_mcp9_norm = float(np.linalg.norm(out[2, 1, MIDDLE_MCP_INDEX]))
        self.assertAlmostEqual(right_mcp9_norm, 1.0, places=5)

    def test_wrist_features_preserve_motion_and_interhand_offsets(self) -> None:
        still = np.zeros((3, 2, 21, 3), dtype=np.float32)
        still[0] = np.nan  # The first frame has no reference wrist.
        still[1:, 1, :, 0] = 0.75
        still[1:, 0, MIDDLE_MCP_INDEX, 1] = 0.25
        still[1:, 1, MIDDLE_MCP_INDEX, 1] = 0.5
        moving = still.copy()
        moving[2, 0, :, 0] += 0.375
        moving[2, 1, :, 0] -= 0.375

        out = normalize_sequence(moving)
        still_out = normalize_sequence(still)
        np.testing.assert_array_equal(
            out[:, :, :WRIST_POSITION_INDEX], still_out[:, :, :WRIST_POSITION_INDEX]
        )
        self.assertTrue(np.isnan(out[0]).all())
        wrist_x = out[1:, :, WRIST_POSITION_INDEX, 0]
        np.testing.assert_allclose(wrist_x, [[-1, 1], [0, 0]])
        np.testing.assert_allclose(
            still_out[1:, :, WRIST_POSITION_INDEX, 0],
            [[-1, 1], [-1, 1]],
        )
        np.testing.assert_allclose(normalize_sequence(moving * 2 + 1), out)

    def test_all_missing_hands_remain_nan(self) -> None:
        out = normalize_sequence(np.full((3, 2, 21, 3), np.nan))
        self.assertEqual(out.shape, (3, 2, 22, 3))
        self.assertTrue(np.isnan(out).all())

    def test_aspect_correction_matches_coordinates_in_equal_units(self) -> None:
        sequence = np.zeros((2, 2, 21, 3), dtype=np.float32)
        sequence[:, :, MIDDLE_MCP_INDEX, 1] = 0.5
        sequence[1, :, :, 1] += 0.25
        corrected = sequence.copy()
        corrected[..., 1] *= 0.5
        np.testing.assert_array_equal(
            normalize_sequence(sequence, aspect_ratio=0.5), normalize_sequence(corrected)
        )

    def test_zero_scale_uses_epsilon_guard(self) -> None:
        # Degenerate hand where all 21 landmarks sit at the same point.
        seq = np.ones((3, 2, 21, 3), dtype=np.float32) * 0.42
        out = normalize_sequence(seq, eps=1e-6)

        self.assertEqual(out.shape, (3, 2, 22, 3))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out, 0.0, atol=1e-6)

    def test_partial_nan_in_hand_becomes_nan_without_breaking_valid_frames(self) -> None:
        seq = np.zeros((2, 2, 21, 3), dtype=np.float32)
        seq[:, 0, MIDDLE_MCP_INDEX] = [0.2, 0.0, 0.0]
        seq[1, 0, 5, 0] = np.nan  # Corrupt one landmark in frame 1 for left hand
        seq[:, 1] = np.nan

        out = normalize_sequence(seq)
        self.assertTrue(np.isfinite(out[0, 0]).all())
        self.assertTrue(np.isnan(out[1, 0]).all())
        self.assertAlmostEqual(
            float(np.linalg.norm(out[0, 0, MIDDLE_MCP_INDEX])), 1.0, places=5
        )

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_sequence(np.zeros((0, 2, 21, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            normalize_sequence(np.zeros((5, 21, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            normalize_sequence(np.zeros((5, 2, 20, 3), dtype=np.float32))
        sequence = np.zeros((5, 2, 21, 3), dtype=np.float32)
        for eps in (0.0, -1.0, float("nan"), float("inf"), 1e-50, 1e40):
            with self.subTest(eps=eps):
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    normalize_sequence(sequence, eps=eps)

    def test_real_processed_clips_normalization_invariants(self) -> None:
        sample_paths = [
            PROJECT_ROOT / "processed" / "hello" / "clip_01.npy",
            PROJECT_ROOT / "processed" / "bathroom" / "clip_04.npy",
            PROJECT_ROOT / "processed" / "help" / "clip_02.npy",
        ]
        for path in sample_paths:
            if not path.exists():
                self.skipTest(f"Dataset file missing: {path}")

            raw = np.load(path, allow_pickle=False)
            norm = normalize_sequence(raw)

            self.assertEqual(norm.shape, (raw.shape[0], 2, 22, 3))
            self.assertEqual(norm.dtype, np.float32)

            for hand_idx in range(2):
                raw_valid = np.isfinite(raw[:, hand_idx]).all(axis=(1, 2))
                norm_valid = np.isfinite(norm[:, hand_idx]).all(axis=(1, 2))
                np.testing.assert_array_equal(norm_valid, raw_valid)

                if not norm_valid.any():
                    self.assertTrue(np.isnan(norm[:, hand_idx]).all())
                    continue

                valid_frames = norm[norm_valid, hand_idx]
                self.assertTrue(np.isfinite(valid_frames).all())
                np.testing.assert_allclose(
                    valid_frames[:, WRIST_INDEX], 0.0, atol=1e-6
                )
                mcp_dists = np.linalg.norm(
                    valid_frames[:, MIDDLE_MCP_INDEX], axis=-1
                )
                self.assertAlmostEqual(float(np.median(mcp_dists)), 1.0, places=5)

    def test_normalize_dataset_preserves_structure_and_guards_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "processed"
            out_dir = tmp_path / "normalized"
            (in_dir / "hello").mkdir(parents=True)

            arr = np.zeros((3, 2, 21, 3), dtype=np.float32)
            arr[:, 1, MIDDLE_MCP_INDEX] = [0.0, 0.25, 0.0]
            arr[:, 0] = np.nan
            sample = in_dir / "hello" / "clip_01.npy"
            np.save(sample, arr, allow_pickle=False)

            with self.assertRaises(ValueError):
                normalize_file(sample, sample)
            with self.assertRaises(ValueError):
                normalize_dataset(in_dir, in_dir)
            nested_output = in_dir / "nested"
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                normalize_dataset(in_dir, nested_output)
            self.assertFalse(nested_output.exists())
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                normalize_dataset(in_dir, tmp_path)
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                normalize_dataset(in_dir, out_dir, eps=float("inf"))
            self.assertFalse(out_dir.exists())

            ok, fail = normalize_dataset(in_dir, out_dir)
            self.assertEqual((ok, fail), (1, 0))
            out_file = out_dir / "hello" / "clip_01.npy"
            self.assertTrue(out_file.exists())
            loaded = np.load(out_file, allow_pickle=False)
            self.assertEqual(loaded.shape, (3, 2, 22, 3))


if __name__ == "__main__":
    unittest.main()
