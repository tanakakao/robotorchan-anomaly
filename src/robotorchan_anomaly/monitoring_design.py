"""Replay and aggregate monitoring metrics for experimental design objectives."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .calibration import RankCalibrator
from .evaluation import (
    DecisionCoverage,
    EventEvaluation,
    TimeInterval,
    decision_coverage,
    evaluate_events,
)
from .events import EventTracker


@dataclass(frozen=True)
class MonitoringStream:
    """One independent evaluation run with externally labelled time exposure.

    Timestamps and intervals are in seconds. Intervals describe the full
    labelled exposure, not just instants sampled by the chosen sensor design.
    Scores must use the scoring policy associated with the fitted calibrator.
    """

    timestamps: ArrayLike
    scores: ArrayLike
    normal_intervals: Sequence[TimeInterval]
    fault_intervals: Sequence[TimeInterval]
    support: ArrayLike = "unknown"


@dataclass(frozen=True)
class MonitoringDesignMetrics:
    """Micro-aggregated event metrics and point-level decision coverage.

    Undefined ratios are None, not zero. Delay is conditional on detection;
    optimize recall too, or explicitly penalize misses in a separate objective.
    Unlabelled alarms are not counted as false alarms or in precision.
    """

    evaluations: tuple[EventEvaluation, ...]
    coverages: tuple[DecisionCoverage, ...]

    @property
    def recall(self) -> float | None:
        detected = sum(len(e.matches) for e in self.evaluations)
        total = detected + sum(len(e.missed_faults) for e in self.evaluations)
        return detected / total if total else None

    @property
    def precision(self) -> float | None:
        detected = sum(len(e.matches) for e in self.evaluations)
        total = detected + sum(
            len(e.false_alarm_ids) + len(e.duplicate_alarm_ids) + len(e.late_alarm_ids)
            for e in self.evaluations
        )
        return detected / total if total else None

    @property
    def false_alarms_per_hour(self) -> float | None:
        seconds = sum(e.normal_seconds for e in self.evaluations)
        false = sum(len(e.false_alarm_ids) for e in self.evaluations)
        return false * 3600 / seconds if seconds else None

    @property
    def abstention_rate(self) -> float | None:
        abstain = sum(c.abstain for c in self.coverages)
        total = abstain + sum(c.normal + c.alert for c in self.coverages)
        return abstain / total if total else None

    @property
    def mean_detection_delay(self) -> float | None:
        delays = [m.delay_seconds for e in self.evaluations for m in e.matches]
        return float(np.mean(delays)) if delays else None


def evaluate_monitoring_design(
    calibrator: RankCalibrator,
    streams: Sequence[MonitoringStream],
    *,
    window: int = 3,
    required: int = 2,
    clear_after: int = 3,
    max_delay_seconds: float | None = None,
) -> MonitoringDesignMetrics:
    """Replay each independent stream with a frozen normal reference.

    Reuse RankCalibrator, EventTracker, evaluate_events and decision_coverage.
    The caller owns model fitting, candidate-specific scoring, calibration,
    sensor costs and design feasibility. No optimization or model update
    happens here. Use development streams for choosing a configuration and
    untouched streams for final evaluation. A sample-count window changes its
    physical duration when the sampling interval changes; this is part of
    the design. Point abstention is not wall-clock coverage between samples.
    """
    if not streams:
        raise ValueError("At least one evaluation stream is required.")
    evaluations = []
    coverages = []
    for stream in streams:
        times = np.asarray(stream.timestamps)
        if (
            times.ndim != 1
            or not times.size
            or times.dtype.kind not in "fiu"
            or not np.isfinite(times).all()
            or np.any(times[1:] <= times[:-1])
        ):
            raise ValueError("Timestamps must be finite and strictly increasing.")
        result = calibrator.detect(stream.scores, support=stream.support)
        if result.decision.shape != times.shape:
            raise ValueError("Scores and timestamps must align.")
        tracker = EventTracker(window=window, required=required, clear_after=clear_after)
        events = []
        for index, (timestamp, decision) in enumerate(zip(times, result.decision, strict=True)):
            update = tracker.step(str(index), decision, timestamp=float(timestamp))
            if update.transition == "opened":
                events.append(update.event)
        evaluations.append(evaluate_events(
            events, normal_intervals=stream.normal_intervals,
            fault_intervals=stream.fault_intervals, max_delay_seconds=max_delay_seconds,
        ))
        coverages.append(decision_coverage(result.decision))
    return MonitoringDesignMetrics(tuple(evaluations), tuple(coverages))
