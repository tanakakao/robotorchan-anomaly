import pytest

from robotorchan_anomaly import (
    AlarmEvent,
    EventMatch,
    TimeInterval,
    decision_coverage,
    evaluate_events,
)


def test_event_delay_false_alarms_and_coverage_have_distinct_denominators():
    result = evaluate_events(
        [
            AlarmEvent(1, 5, 14),
            AlarmEvent(2, 12),
            AlarmEvent(3, 13),
            AlarmEvent(4, 16),
            AlarmEvent(5, 24),
            AlarmEvent(6, 37),
            AlarmEvent(7, 50),
        ],
        normal_intervals=[TimeInterval(0, 10), TimeInterval(20, 30)],
        fault_intervals=[TimeInterval(10, 20), TimeInterval(30, 40)],
        max_delay_seconds=4,
    )
    assert result.matches == (EventMatch(0, 2, 2),)
    assert result.missed_faults == (1,)
    assert result.false_alarm_ids == (1, 5)
    assert result.duplicate_alarm_ids == (3,)
    assert result.late_alarm_ids == (4, 6)
    assert result.unlabeled_alarm_ids == (7,)
    assert result.normal_seconds == 20
    assert result.false_alarms_per_hour == 360
    assert result.recall == 0.5
    assert result.precision == pytest.approx(1 / 6)
    assert decision_coverage(["normal", "abstain", "alert", "abstain"]).abstention_rate == 0.5


def test_overlapping_labels_maximize_matches_then_minimize_delays():
    result = evaluate_events(
        [AlarmEvent(1, 4), AlarmEvent(2, 7), AlarmEvent(3, 11)],
        normal_intervals=[],
        fault_intervals=[TimeInterval(1, 12), TimeInterval(2, 6), TimeInterval(3, 10)],
    )
    assert result.matches == (EventMatch(0, 3, 10), EventMatch(1, 1, 2), EventMatch(2, 2, 4))
    result = evaluate_events(
        [AlarmEvent(1, 8), AlarmEvent(2, 11)],
        normal_intervals=[],
        fault_intervals=[TimeInterval(1, 12), TimeInterval(2, 12), TimeInterval(3, 12)],
    )
    assert result.missed_faults == (0,)
    assert sum(match.delay_seconds for match in result.matches) == 14


def test_half_open_interval_and_zero_exposure():
    result = evaluate_events(
        [AlarmEvent(1, 10)],
        normal_intervals=[],
        fault_intervals=[TimeInterval(0, 10)],
    )
    assert result.missed_faults == (0,)
    assert result.precision is None and result.false_alarms_per_hour is None
    assert decision_coverage([]).abstention_rate is None
    assert decision_coverage(["abstain", "abstain"]).abstention_rate == 1
    with pytest.raises(ValueError, match="overlap"):
        evaluate_events(
            [], normal_intervals=[TimeInterval(0, 10)], fault_intervals=[TimeInterval(9, 11)]
        )


def test_time_coverage_uses_caller_assigned_slots():
    result = decision_coverage(["normal", "abstain", "alert"], durations_seconds=[2, 5, 1])
    assert result.observed_seconds == 8
    assert result.scorable_seconds == 3
    assert result.abstention_rate == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="zip"):
        decision_coverage(["normal", "abstain"], durations_seconds=[1])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        decision_coverage(["normal"], durations_seconds=[-1])
