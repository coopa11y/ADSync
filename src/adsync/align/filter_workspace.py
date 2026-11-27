"""Disk-backed forward/backward filtering for long waveform bands."""

import os
from tempfile import TemporaryFile

import numpy as np
from scipy.signal import sosfilt, sosfilt_zi, sosfiltfilt

_BLOCK_SAMPLES = 1 << 19


def zero_phase(sos, signal, *, dtype):
    """Match SciPy's default odd padding; keep only the final cast in RAM."""
    if signal.ndim != 1 or signal.size <= _BLOCK_SAMPLES:
        return sosfiltfilt(sos, signal).astype(dtype, copy=False)
    taps = 2 * len(sos) + 1 - min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    edge = 3 * taps
    left = 2 * signal[0] - signal[1:edge + 1][::-1]
    right = 2 * signal[-1] - signal[-edge - 1:-1][::-1]
    initial = sosfilt_zi(sos)
    size = signal.size + 2 * edge
    with TemporaryFile(dir=os.environ.get("ADSYNC_SCRATCH_DIR")) as file:
        intermediate = np.memmap(file, mode="w+", dtype=np.result_type(sos, signal), shape=(size,))
        try:
            intermediate[:edge], state = sosfilt(sos, left, zi=initial * left[0])
            for first in range(0, signal.size, _BLOCK_SAMPLES):
                block = signal[first:first + _BLOCK_SAMPLES]
                intermediate[edge + first:edge + first + block.size], state = sosfilt(sos, block, zi=state)
            intermediate[-edge:], _ = sosfilt(sos, right, zi=state)
            state = initial * intermediate[-1]
            for end in range(size, 0, -_BLOCK_SAMPLES):
                block = intermediate[max(0, end - _BLOCK_SAMPLES):end][::-1]
                block[:], state = sosfilt(sos, block, zi=state)
            del block
            return np.array(intermediate[edge:-edge], dtype=dtype, copy=True)
        finally:
            del intermediate
