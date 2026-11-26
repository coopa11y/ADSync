"""Audio preprocessing before feature extraction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfilt

from adsync.utils.mathx import rms_normalize

_BLOCK_SAMPLES = 256 * 1024


def _highpass_blocks(y: NDArray[np.floating], sos: NDArray[np.floating]) -> NDArray[np.floating]:
    """Filter on the time axis with the same zero initial state as sosfilt."""
    result = np.empty_like(y)
    state = np.zeros((len(sos), *y.shape[:-1], 2), dtype=sos.dtype)
    for start in range(0, y.shape[-1], _BLOCK_SAMPLES):
        block = slice(start, start + _BLOCK_SAMPLES)
        filtered, state = sosfilt(sos, y[..., block], zi=state)
        result[..., block] = filtered
    return result


def _normalize_blocks(
    y: NDArray[np.floating], target_db: float, *, owned: bool,
) -> NDArray[np.floating]:
    """Measure one RMS over the whole signal without a full-length square."""
    total = 0.0
    for start in range(0, y.shape[-1], _BLOCK_SAMPLES):
        block = y[..., start:start + _BLOCK_SAMPLES]
        total += float(np.sum(np.square(block), dtype=np.float64))
    rms = np.sqrt(np.asarray(total / y.size, dtype=y.dtype))
    if rms < 1e-10:
        return y
    gain = 10 ** (target_db / 20.0) / rms
    return np.multiply(y, gain, out=y if owned else None)


def preprocess(
    y: NDArray[np.floating],
    sr: int,
    *,
    highpass_hz: float = 80.0,
    normalize_db: float = -20.0,
    trim_silence: bool = True,
    trim_top_db: float = 40.0,
) -> NDArray[np.floating]:
    """Mild preprocessing: high-pass, normalize, trim silence."""
    long_input = y.shape[-1] > _BLOCK_SAMPLES
    # high-pass filter to remove rumble
    if highpass_hz > 0:
        sos = butter(4, highpass_hz, btype="high", fs=sr, output="sos")
        y = _highpass_blocks(y, sos) if long_input else sosfilt(sos, y).astype(y.dtype)

    # mild RMS normalization
    if long_input:
        y = _normalize_blocks(y, normalize_db, owned=highpass_hz > 0)
    else:
        y = rms_normalize(y, target_db=normalize_db)

    # trim leading/trailing digital silence
    if trim_silence:
        import librosa
        y_trimmed, _ = librosa.effects.trim(y, top_db=trim_top_db)
        if len(y_trimmed) > sr:  # only use trimmed if it keeps a reasonable length
            y = y_trimmed

    return y
