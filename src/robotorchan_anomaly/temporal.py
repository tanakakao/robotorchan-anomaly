"""Past-only subsequence and drift detection, and retrospective segmentation."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import _as_scores


def past_subsequence_scores(
    values: ArrayLike, *, window: int, lookback: int, normalize: bool = True
) -> NDArray[np.float64]:
    """Return nearest past-window distances at each query window's right edge.

    The reference contains at most lookback observations ending before the
    query starts. Warm-up and windows without a finite match return NaN.
    Z-normalization emphasizes shape. Set normalize=False for amplitude.
    """
    if (
        not isinstance(window, Integral)
        or not isinstance(lookback, Integral)
        or window < 3
        or lookback < window
    ):
        raise ValueError("Require integer sizes with lookback >= window >= 3.")
    signal = _as_scores(values)
    import stumpy

    scores = np.full(signal.shape, np.nan)
    for right in range(2 * window - 1, signal.size):
        start = right - window + 1
        query = signal[start : right + 1]
        if not np.isfinite(query).all():
            continue
        reference = signal[max(0, start - lookback) : start]
        distances = stumpy.mass(query, reference, normalize=normalize)
        finite = distances[np.isfinite(distances)]
        if finite.size:
            scores[right] = finite.min()
    return scores


def offline_changepoints(
    values: ArrayLike, *, penalty: float, min_size: int = 2
) -> NDArray[np.intp]:
    """Return interior PELT boundaries as zero-based starts of new segments.

    Samples may be univariate or multivariate. Missing data must be handled
    before offline segmentation. Boundaries are retrospective estimates.
    """
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be finite and positive.")
    if not isinstance(min_size, Integral) or min_size < 2:
        raise ValueError("min_size must be an integer of at least 2.")
    signal = np.asarray(values)
    if (
        signal.ndim not in (1, 2)
        or signal.dtype.kind not in "fiu"
        or signal.size == 0
        or not np.isfinite(signal).all()
    ):
        raise ValueError("PELT requires finite numeric samples with shape (n,) or (n, d).")
    if signal.shape[0] < 2 * min_size:
        return np.empty(0, dtype=np.intp)
    import ruptures

    boundaries = ruptures.Pelt(model="l2", min_size=min_size, jump=1).fit_predict(
        signal.astype(np.float64, copy=False), pen=penalty
    )
    return np.asarray(boundaries[:-1], dtype=np.intp)


def online_mean_changes(
    values: ArrayLike, *, delta: float = 0.002, clock: int = 1
) -> NDArray[np.intp]:
    """Replay ADWIN in order and return zero-based notification indices.

    Missing observations do not update ADWIN and keep their position in the
    original sequence. A notification is evidence of a change in mean.
    """
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must be finite and between zero and one.")
    if not isinstance(clock, Integral) or clock < 1:
        raise ValueError("clock must be a positive integer.")
    samples = _as_scores(values)
    from river.drift import ADWIN

    detector = ADWIN(delta=delta, clock=clock)
    notifications = []
    for index, value in enumerate(samples):
        if np.isnan(value):
            continue
        detector.update(float(value))
        if detector.drift_detected:
            notifications.append(index)
    return np.asarray(notifications, dtype=np.intp)
