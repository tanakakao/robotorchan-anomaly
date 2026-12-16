"""Evaluation of time-based alarms and decision availability."""

import itertools
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .events import _DECISIONS, AlarmEvent, Decision


@dataclass(frozen=True)
class TimeInterval:
    """Half-open interval [start, end), measured in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if not isfinite(self.start) or not isfinite(self.end) or not self.start < self.end:
            raise ValueError("Require finite start < end.")
        if not isfinite(self.end - self.start):
            raise ValueError("Interval duration must be finite.")


@dataclass(frozen=True)
class EventMatch:
    """One alarm assigned to a fault, with its delay in seconds."""

    fault_index: int
    event_id: int
    delay_seconds: float


@dataclass(frozen=True)
class EventEvaluation:
    """Counts and metrics for a single labeled stream."""

    matches: tuple[EventMatch, ...]
    missed_faults: tuple[int, ...]
    false_alarm_ids: tuple[int, ...]
    duplicate_alarm_ids: tuple[int, ...]
    late_alarm_ids: tuple[int, ...]
    unlabeled_alarm_ids: tuple[int, ...]
    normal_seconds: float

    @property
    def false_alarms_per_hour(self) -> float | None:
        return (
            len(self.false_alarm_ids) / self.normal_seconds * 3600 if self.normal_seconds else None
        )

    @property
    def recall(self) -> float | None:
        faults = len(self.matches) + len(self.missed_faults)
        return len(self.matches) / faults if faults else None

    @property
    def precision(self) -> float | None:
        alerts = (
            len(self.matches)
            + len(self.false_alarm_ids)
            + len(self.duplicate_alarm_ids)
            + len(self.late_alarm_ids)
        )
        return len(self.matches) / alerts if alerts else None


@dataclass(frozen=True)
class DecisionCoverage:
    """Availability by observation count and optional time exposure."""

    normal: int
    alert: int
    abstain: int
    observed_seconds: float | None = None
    scorable_seconds: float | None = None

    @property
    def abstention_rate(self) -> float | None:
        total = self.normal + self.alert + self.abstain
        return self.abstain / total if total else None


def decision_coverage(
    decisions: Iterable[Decision], *, durations_seconds: Iterable[float] | None = None
) -> DecisionCoverage:
    """Count decisions and optionally sum caller-defined nonoverlapping time slots."""
    counts = dict.fromkeys(_DECISIONS, 0)
    seconds = dict.fromkeys(_DECISIONS, 0.0)
    pairs = (
        ((decision, 0.0) for decision in decisions)
        if durations_seconds is None
        else zip(decisions, durations_seconds, strict=True)
    )
    for decision, duration in pairs:
        if decision not in counts:
            raise ValueError("decision must be normal, alert, or abstain.")
        if not isfinite(duration) or duration < 0:
            raise ValueError("Decision durations must be finite and nonnegative.")
        counts[decision] += 1
        seconds[decision] += duration
    if durations_seconds is None:
        return DecisionCoverage(**counts)
    observed = sum(seconds.values())
    if not isfinite(observed):
        raise ValueError("Total decision duration must be finite.")
    return DecisionCoverage(
        **counts, observed_seconds=observed, scorable_seconds=seconds["normal"] + seconds["alert"]
    )


def _overlapping_matches(
    choices: list[range], event_times: list[float], faults: Sequence[TimeInterval]
) -> dict[int, int]:
    """Find minimum-cost maximum matching by successive shortest augmenting paths."""
    # Vertices below fault_count are faults, followed by alarms, source and sink.
    fault_count = len(faults)
    source = fault_count + len(event_times)
    sink = source + 1
    times = [Fraction(float(time)) for time in event_times]
    starts = [Fraction(float(interval.start)) for interval in faults]
    matching: dict[int, int] = {}
    while True:
        used = set(matching.values())
        edges: list[tuple[int, int, Fraction]] = []
        for fault, eligible in enumerate(choices):
            if fault not in matching:
                edges.append((source, fault, Fraction(0)))
            for alarm in eligible:
                delay = times[alarm] - starts[fault]
                if matching.get(fault) == alarm:
                    edges.append((fault_count + alarm, fault, -delay))
                else:
                    edges.append((fault, fault_count + alarm, delay))
        edges.extend(
            (fault_count + alarm, sink, Fraction(0))
            for alarm in range(len(times))
            if alarm not in used
        )
        distance = {source: Fraction(0)}
        previous: dict[int, int] = {}
        for _ in range(sink):
            changed = False
            for origin, target, cost in edges:
                if origin in distance and (
                    target not in distance or distance[origin] + cost < distance[target]
                ):
                    distance[target] = distance[origin] + cost
                    previous[target] = origin
                    changed = True
            if not changed:
                break
        if sink not in previous:
            return matching
        alarm_vertex = previous[sink]
        while alarm_vertex != source:
            fault = previous[alarm_vertex]
            # From the sink backwards, forward edges overwrite older assignments.
            matching[fault] = alarm_vertex - fault_count
            alarm_vertex = previous[fault]


def evaluate_events(
    events: Iterable[AlarmEvent],
    *,
    normal_intervals: Iterable[TimeInterval],
    fault_intervals: Sequence[TimeInterval],
    max_delay_seconds: float | None = None,
) -> EventEvaluation:
    """Use alarm opening times to match labeled faults at most once each.

    Normal exposure comes from external labels and is independent of abstentions.
    A pre-fault alarm receives no detection credit even if it remains active.
    Denominators of zero yield None. Fault indices refer to the caller's order.
    """
    if max_delay_seconds is not None and (not isfinite(max_delay_seconds) or max_delay_seconds < 0):
        raise ValueError("max_delay_seconds must be finite and nonnegative.")
    alarms = sorted(events, key=lambda event: (event.opened_at, event.event_id))
    if len({event.event_id for event in alarms}) != len(alarms):
        raise ValueError("Each event ID must appear once per evaluated stream.")
    normal = sorted(normal_intervals, key=lambda interval: interval.start)
    if any(a.end > b.start for a, b in itertools.pairwise(normal)):
        raise ValueError("Normal intervals must not overlap.")
    normal_starts = [interval.start for interval in normal]
    exposure = sum((interval.end - interval.start for interval in normal), 0.0)
    if not isfinite(exposure):
        raise ValueError("Total normal exposure must be finite.")
    event_times = [event.opened_at for event in alarms]
    choices = []
    inside_fault: set[int] = set()
    eligible: set[int] = set()
    overlapping = False
    for fault in fault_intervals:
        normal_index = bisect_left(normal_starts, fault.end) - 1
        if normal_index >= 0 and normal[normal_index].end > fault.start:
            raise ValueError("Normal and fault intervals must not overlap.")
        left = bisect_left(event_times, fault.start)
        right = bisect_left(event_times, fault.end)
        inside_fault.update(range(left, right))
        end = right
        if max_delay_seconds is not None:
            # Compare elapsed seconds, avoiding rounding from adding to an epoch timestamp.
            end = bisect_right(
                event_times,
                max_delay_seconds,
                left,
                right,
                key=lambda time, start=fault.start: time - start,
            )
        choice = range(left, end)
        overlapping |= not eligible.isdisjoint(choice)
        eligible.update(choice)
        choices.append(choice)
    if overlapping:
        assigned = _overlapping_matches(choices, event_times, fault_intervals)
    else:
        assigned = {fault: choice.start for fault, choice in enumerate(choices) if choice}

    matches = tuple(
        EventMatch(fault, alarms[alarm].event_id, event_times[alarm] - fault_intervals[fault].start)
        for fault, alarm in sorted(assigned.items())
    )
    used = set(assigned.values())
    false, duplicates, late, unlabeled = [], [], [], []
    for index, event in enumerate(alarms):
        if index in used:
            continue
        normal_index = bisect_right(normal_starts, event.opened_at) - 1
        if index in eligible:
            duplicates.append(event.event_id)
        elif index in inside_fault:
            late.append(event.event_id)
        elif normal_index >= 0 and event.opened_at < normal[normal_index].end:
            false.append(event.event_id)
        else:
            unlabeled.append(event.event_id)
    return EventEvaluation(
        matches,
        tuple(index for index in range(len(fault_intervals)) if index not in assigned),
        tuple(false),
        tuple(duplicates),
        tuple(late),
        tuple(unlabeled),
        exposure,
    )
