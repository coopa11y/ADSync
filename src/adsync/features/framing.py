"""Extract centered FFT windows without padding internal block boundaries."""

import numpy as np


def centered_samples(y, n_fft, hop, first, stop):
    pad = n_fft // 2
    start = first * hop - pad
    end = (stop - 1) * hop - pad + n_fft
    samples = y[max(0, start):min(len(y), end)]
    if start < 0 or end > len(y):
        samples = np.pad(samples, (max(0, -start), max(0, end - len(y))))
    return samples
