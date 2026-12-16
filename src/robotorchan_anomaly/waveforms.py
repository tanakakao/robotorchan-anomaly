"""Waveform features for monitoring on the window's right edge."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import _as_scores


def welch_features(
    waveform: ArrayLike,
    *,
    sample_rate: float,
    bands: Sequence[tuple[float, float]],
    segment_length: int,
) -> NDArray[np.float64]:
    """Return RMS followed by integrated Welch power for each [low, high) band.

    The entire window must be observed. A missing sample yields a vector of
    NaNs so calibration can abstain. Use the same settings for each window.
    """
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and positive.")
    samples = _as_scores(waveform)
    if not isinstance(segment_length, Integral) or not 2 <= segment_length <= samples.size:
        raise ValueError("segment_length must be an integer between 2 and waveform size.")
    frequency = np.fft.rfftfreq(segment_length, d=1 / sample_rate)
    bins = []
    for low, high in bands:
        if not 0 <= low < high <= sample_rate / 2:
            raise ValueError("Bands must satisfy 0 <= low < high <= Nyquist.")
        included = (low <= frequency) & (frequency < high)
        if not included.any():
            raise ValueError("Each band must contain a Welch frequency bin.")
        bins.append(included)
    if np.isnan(samples).any():
        return np.full(1 + len(bins), np.nan)
    from scipy.signal import welch

    _, density = welch(samples, fs=sample_rate, nperseg=segment_length)
    features = np.asarray(
        [
            np.sqrt(np.mean(samples**2)),
            *(density[indices].sum() * sample_rate / segment_length for indices in bins),
        ]
    )
    if not np.isfinite(features).all():
        raise ValueError("Waveform features must be finite.")
    return features
