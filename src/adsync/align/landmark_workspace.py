"""Bound the spectral workspace while preserving exact peak selection."""
from __future__ import annotations

from tempfile import TemporaryFile

import librosa
import numpy as np
from scipy.ndimage import maximum_filter

from adsync.features.framing import centered_samples


def scan_peaks(y, n_fft, hop, frames, low, high, neighborhood, percentile, block, scratch):
    """Return peak coordinates and magnitudes with a whole-track noise floor."""
    def magnitudes(first, stop):
        signal = centered_samples(y, n_fft, hop, first, stop)
        spectrum = librosa.stft(signal, n_fft=n_fft, hop_length=hop, center=False)
        return 20.0 * np.log10(np.abs(spectrum[low:high]) + 1e-10)

    # An exact percentile needs all values, but they need not be a RAM array.
    with TemporaryFile(dir=scratch) as file:
        bins = high - low
        values = np.memmap(file, mode="w+", dtype=np.result_type(y.dtype, np.float32),
                           shape=(frames * bins,))
        try:
            for first in range(0, frames, block):
                stop = min(frames, first + block)
                values[first * bins:stop * bins] = magnitudes(first, stop).ravel()
            floor = np.percentile(values, percentile, overwrite_input=True)
        finally:
            del values

    freq_radius, time_radius = neighborhood
    chunks = []
    for first in range(0, frames, block):
        stop = min(frames, first + block)
        left, right = max(0, first - time_radius), min(frames, stop + time_radius)
        data = magnitudes(left, right)
        region = slice(first - left, stop - left)
        core = data[:, region]
        maxima = maximum_filter(data, size=(2 * freq_radius + 1, 2 * time_radius + 1))
        f, t = np.nonzero((core == maxima[:, region]) & (core > floor))
        if t.size:
            chunks.append((f, t + first, core[f, t]))
    if not chunks:
        return None
    return tuple(np.concatenate(column) for column in zip(*chunks, strict=True))
