"""Conservative upper-tail ranks from held-out normal scores."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_scores(scores: ArrayLike) -> NDArray[np.float64]:
    data = np.asarray(scores)
    if data.ndim != 1 or data.dtype.kind not in "iuf":
        raise ValueError("Scores must be a one-dimensional real numeric array.")
    data = data.astype(np.float64, copy=False)
    if np.isinf(data).any():
        raise ValueError("Infinite scores are invalid.")
    return data


@dataclass(frozen=True)
class DetectionResult:
    """Per-sample arrays and identifiers for the reference used to judge them."""

    score: NDArray[np.float64]
    p_value: NDArray[np.float64]
    decision: NDArray[np.str_]
    support: NDArray[np.str_]
    reason: NDArray[np.str_]
    score_id: str
    profile_id: str


class RankCalibrator:
    """Calibrate scores with p = (1 + count(reference >= score)) / (n + 1).

    Point-level validity relies on exchangeable normal scores from a fixed
    scoring procedure. The p-value measures rarity under the normal reference
    and does not estimate the probability of a fault.
    """

    def __init__(self, *, alpha: float, score_id: str, profile_id: str) -> None:
        if not np.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("alpha must be finite and strictly between zero and one.")
        if not isinstance(score_id, str) or not score_id.strip():
            raise ValueError("score_id must be a non-empty string.")
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("profile_id must be a non-empty string.")
        self._alpha = float(alpha)
        self._score_id = score_id
        self._profile_id = profile_id
        self._reference: NDArray[np.float64] | None = None

    def fit(self, scores: ArrayLike) -> Self:
        """Copy and sort a non-empty, finite normal calibration reference."""
        data = _as_scores(scores)
        if not data.size or np.isnan(data).any():
            raise ValueError("Calibration requires non-empty finite normal scores.")
        self._reference = np.sort(data)
        return self

    def _p_values(
        self, data: NDArray[np.float64], reference: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        left = np.searchsorted(reference, data, side="left")
        p_value = (1 + reference.size - left) / (reference.size + 1)
        p_value[np.isnan(data)] = np.nan
        return p_value

    def p_values(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Return normal-reference p-values, preserving NaN for missing scores."""
        reference = self._reference
        if reference is None:
            raise RuntimeError("Fit the calibrator before computing p-values.")
        return self._p_values(_as_scores(scores), reference)

    def detect(
        self,
        scores: ArrayLike,
        *,
        support: ArrayLike = "unknown",
        score_id: str | None = None,
        profile_id: str | None = None,
    ) -> DetectionResult:
        """Return normal, alert or abstain decisions and separate support status.

        Supply identifiers when consuming scores in a monitoring integration.
        If supplied, both identifiers are checked against the reference.
        """
        reference = self._reference
        if reference is None:
            raise RuntimeError("Fit the calibrator before making decisions.")
        if (score_id is not None and score_id != self._score_id) or (
            profile_id is not None and profile_id != self._profile_id
        ):
            raise ValueError("Score or profile identifier differs from the calibration reference.")
        data = _as_scores(scores)
        support_state = np.asarray(support)
        allowed = ("unknown", "in_support", "out_of_support")
        if not np.isin(support_state, allowed).all():
            raise ValueError("support must be unknown, in_support, or out_of_support.")
        if support_state.ndim != 0 and support_state.shape != data.shape:
            raise ValueError("support must be scalar or match the one-dimensional scores.")
        support_state = np.broadcast_to(support_state, data.shape).copy()
        p_value = self._p_values(data, reference)
        reason = np.full(data.shape, "", dtype="<U24")
        if 1 / (reference.size + 1) > self._alpha:
            reason[:] = "insufficient_calibration"
        reason[support_state == "out_of_support"] = "out_of_support"
        reason[np.isnan(data)] = "missing_score"
        decision = np.where(
            reason != "", "abstain", np.where(p_value <= self._alpha, "alert", "normal")
        )
        return DetectionResult(
            data.copy(), p_value, decision, support_state, reason, self._score_id, self._profile_id
        )
