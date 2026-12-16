"""Bounded calibration updates using delayed, externally confirmed labels."""

from collections import deque
from math import isfinite
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .calibration import DetectionResult, RankCalibrator, _as_scores


class ConfirmedNormalCalibrator:
    """Score first and incorporate only externally confirmed normal scores.

    The reference and the list of awaiting observations are both bounded.
    Use one instance per stream and call detect and confirm in arrival order.
    Confirmations identify both the sample ID and its observation time.
    """

    def __init__(
        self,
        normal_scores: ArrayLike,
        *,
        alpha: float,
        score_id: str,
        profile_id: str,
        reference_size: int,
        max_pending: int,
    ) -> None:
        if (
            not isinstance(reference_size, Integral)
            or not isinstance(max_pending, Integral)
            or min(reference_size, max_pending) < 1
        ):
            raise ValueError("reference_size and max_pending must be positive integers.")
        scores = _as_scores(normal_scores)
        if not scores.size or not np.isfinite(scores).all():
            raise ValueError("Initialization requires finite normal scores.")
        self._reference = deque(scores[-reference_size:], maxlen=reference_size)
        self._calibrator = RankCalibrator(alpha=alpha, score_id=score_id, profile_id=profile_id)
        self._calibrator.fit(list(self._reference))
        self._pending: dict[tuple[str, float], float] = {}
        self._max_pending = max_pending
        self._arrived_at = -float("inf")
        self._observed_at = -float("inf")

    def detect(
        self,
        sample_id: str,
        score: float,
        *,
        timestamp: float,
        support: Literal["unknown", "in_support", "out_of_support"] = "unknown",
    ) -> DetectionResult:
        """Score a new observation against the reference available on arrival."""
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        if (
            not isfinite(timestamp)
            or timestamp < self._arrived_at
            or timestamp <= self._observed_at
        ):
            raise ValueError("New observations must arrive in timestamp order.")
        result = self._calibrator.detect([score], support=support)
        self._arrived_at = self._observed_at = timestamp
        if np.isfinite(result.score[0]) and support != "out_of_support":
            if len(self._pending) == self._max_pending:
                del self._pending[next(iter(self._pending))]
            self._pending[sample_id, timestamp] = float(result.score[0])
        return result

    def confirm(
        self, sample_id: str, *, observed_at: float, is_normal: bool, available_at: float
    ) -> bool:
        """Apply a label when it becomes available, returning True on adaptation.

        Repeated confirmations and observations outside the bounded pending
        window have no effect.
        """
        if (
            not isinstance(sample_id, str)
            or not sample_id.strip()
            or not isfinite(observed_at)
            or not isfinite(available_at)
            or available_at < max(observed_at, self._arrived_at)
            or not isinstance(is_normal, (bool, np.bool_))
        ):
            raise ValueError("A confirmation requires valid IDs, times, label and arrival order.")
        self._arrived_at = available_at
        score = self._pending.pop((sample_id, observed_at), None)
        if score is None or not is_normal:
            return False
        self._reference.append(score)
        self._calibrator.fit(list(self._reference))
        return True
