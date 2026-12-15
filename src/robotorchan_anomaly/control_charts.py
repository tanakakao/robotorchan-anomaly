"""Causal EWMA and two-sided CUSUM scores for standardized observations."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import _as_scores


def ewma(values: ArrayLike, *, smoothing: float, initial: float = 0.0) -> NDArray[np.float64]:
    """Return z[t] = smoothing * x[t] + (1 - smoothing) * z[t-1].

    Missing inputs output NaN and leave the previous state intact. Use the
    absolute value for two-sided anomaly ranking.
    """
    if not np.isfinite(smoothing) or not 0 < smoothing <= 1 or not np.isfinite(initial):
        raise ValueError("Require 0 < smoothing <= 1 and a finite initial state.")
    data = _as_scores(values)
    result = np.full(data.shape, np.nan)
    current = float(initial)
    for index, value in enumerate(data):
        if not np.isnan(value):
            current = smoothing * value + (1 - smoothing) * current
            result[index] = current
    return result


def cusum(
    values: ArrayLike,
    *,
    allowance: float = 0.5,
    initial: tuple[float, float] = (0.0, 0.0),
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return positive and negative cumulative deviations.

    Missing values leave both accumulators intact and produce NaN outputs.
    Take the pointwise maximum for a two-sided high-is-anomalous score.
    """
    start = np.asarray(initial, dtype=float)
    if (
        not np.isfinite(allowance)
        or allowance < 0
        or start.shape != (2,)
        or not np.isfinite(start).all()
        or (start < 0).any()
    ):
        raise ValueError("Allowances and both initial accumulators must be finite and nonnegative.")
    data = _as_scores(values)
    upper = np.full(data.shape, np.nan)
    lower = np.full(data.shape, np.nan)
    positive, negative = map(float, start)
    for index, value in enumerate(data):
        if not np.isnan(value):
            positive = max(0.0, positive + float(value) - allowance)
            negative = max(0.0, negative - float(value) - allowance)
            if not np.isfinite(positive) or not np.isfinite(negative):
                raise ValueError("CUSUM accumulator exceeds the floating-point range.")
            upper[index] = positive
            lower[index] = negative
    return upper, lower
