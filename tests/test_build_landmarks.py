import unittest

import numpy as np

from pipeline.build_landmarks import MAX_TRACK_GAP, HandTracks


class HandTracksTests(unittest.TestCase):
    def test_nearby_wrists_keep_their_slots_when_handedness_flickers(self) -> None:
        tracks = HandTracks()
        left = np.full((21, 3), [0.2, 0.3, 0.0])
        right = np.full((21, 3), [0.8, 0.3, 0.0])
        tracks.assign(0, [left, right], [0.05, 0.95])
        shifted_left = left + [0.01, 0, 0]
        shifted_right = right + [-0.01, 0, 0]

        frame = tracks.assign(1, [shifted_right, shifted_left], [0.2, 0.8])
        np.testing.assert_allclose(frame, [shifted_left, shifted_right])

    def test_old_track_does_not_override_a_new_handedness_detection(self) -> None:
        tracks = HandTracks()
        hand = np.zeros((21, 3))
        tracks.assign(0, [hand], [0.1])
        frame = tracks.assign(MAX_TRACK_GAP + 1, [hand], [0.9])
        self.assertTrue(np.isnan(frame[0]).all())
        np.testing.assert_array_equal(frame[1], hand)
