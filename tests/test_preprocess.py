"""Chunked preprocessing preserves the full-signal result."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from adsync.features.preprocess import _highpass_blocks, preprocess
from adsync.utils.mathx import rms_normalize


class PreprocessTests(TestCase):
    def test_highpass_carries_exact_filter_state_between_blocks(self) -> None:
        y = np.random.default_rng(7).normal(size=(2, 523))[:, ::2].astype(np.float32)
        y[0, 78:81] = (1, 0, -1)
        sos = butter(4, 80, btype="high", fs=16000, output="sos")
        with patch("adsync.features.preprocess._BLOCK_SAMPLES", 79):
            actual = _highpass_blocks(y, sos)
        np.testing.assert_array_equal(actual, sosfilt(sos, y).astype(y.dtype))

    def test_normalizes_whole_track_without_mutating_input(self) -> None:
        for dtype in (np.float32, np.float64):
            for highpass_hz in (0.0, 80.0):
                with self.subTest(dtype=dtype, highpass=highpass_hz):
                    source = np.random.default_rng(12).normal(size=(2, 2496)).astype(dtype)
                    y = source[:, ::2]
                    y[:, :700] *= 0.001
                    before = y.copy()
                    if highpass_hz:
                        sos = butter(4, highpass_hz, btype="high", fs=16000, output="sos")
                        filtered = sosfilt(sos, y).astype(dtype)
                    else:
                        filtered = y
                    expected = rms_normalize(filtered, target_db=-14)
                    with patch("adsync.features.preprocess._BLOCK_SAMPLES", 79):
                        actual = preprocess(y, 16000, highpass_hz=highpass_hz,
                                            normalize_db=-14, trim_silence=False)
                    self.assertEqual(actual.dtype, dtype)
                    np.testing.assert_array_equal(y, before)
                    np.testing.assert_allclose(actual, expected, rtol=5e-7, atol=1e-9)

    def test_silence_and_trim_behavior_are_preserved(self) -> None:
        rng = np.random.default_rng(15)
        quiet = np.zeros(4096, dtype=np.float32)
        y = np.zeros(12000, dtype=np.float32)
        y[4000:8000] = rng.normal(0, 0.1, size=4000)
        normalized = rms_normalize(y)
        expected, _ = librosa.effects.trim(normalized, top_db=40.0)
        with patch("adsync.features.preprocess._BLOCK_SAMPLES", 79):
            np.testing.assert_array_equal(preprocess(quiet, 2000), quiet)
            actual = preprocess(y, 2000, highpass_hz=0)
        self.assertLess(len(actual), len(y))
        np.testing.assert_allclose(actual, expected, rtol=5e-7, atol=1e-9)
