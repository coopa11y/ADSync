"""Native bounded analysis retains the in-memory alignment evidence."""
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, sosfiltfilt

from adsync.align import filter_workspace, fingerprint


class AnalysisWorkspaceTests(TestCase):
    def test_landmarks_match_across_boundaries_and_ties(self):
        rng = np.random.default_rng(54)
        clock = np.arange(110123) / 16000
        tone = np.sin(2 * np.pi * 431 * clock).astype(np.float32)
        noisy = tone + rng.standard_normal(len(clock), dtype=np.float32) * 0.25
        noisy[3072:19000] = 0
        with TemporaryDirectory() as scratch, patch.dict("os.environ", ADSYNC_SCRATCH_DIR=scratch):
            with patch.object(fingerprint, "_LANDMARK_BLOCK_FRAMES", 37):
                for signal in (tone, noisy, noisy.astype(np.float64), np.zeros(11023, np.float32)):
                    expected = fingerprint._landmarks_in_memory(signal, 16000)
                    actual = fingerprint._landmarks(signal, 16000)
                    for result, reference in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(result, reference)

    def test_landmark_workspace_failure_has_a_distinct_error(self):
        with patch.object(fingerprint, "_LANDMARK_BLOCK_FRAMES", 2):
            with patch.object(fingerprint, "scan_peaks", side_effect=OSError("scratch full")):
                with self.assertRaisesRegex(fingerprint.LandmarkExtractionError, "scratch full"):
                    fingerprint._landmarks(np.zeros(16000, np.float32), 16000)

    def test_filter_matches_scipy_at_block_edges(self):
        y = np.random.default_rng(31).standard_normal(8003)
        with TemporaryDirectory() as scratch, patch.dict("os.environ", ADSYNC_SCRATCH_DIR=scratch):
            with patch.object(filter_workspace, "_BLOCK_SAMPLES", 37):
                for order in (3, 4):
                    sos = butter(order, 0.3, output="sos")
                    for dtype in (np.float32, np.float64):
                        got = filter_workspace.zero_phase(sos, y, dtype=dtype)
                        np.testing.assert_array_equal(got, sosfiltfilt(sos, y).astype(dtype))
