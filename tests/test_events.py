import pytest

from robotorchan_anomaly import AlarmEvent, EventTracker


def test_open_hold_and_close_with_three_consecutive_normal_points():
    tracker = EventTracker()
    decisions = ["alert", "abstain", "alert", "normal", "abstain", "normal", "normal", "normal"]
    results = [tracker.step(str(i), d, timestamp=i) for i, d in enumerate(decisions)]
    assert [r.transition for r in results] == [
        None,
        None,
        "opened",
        None,
        None,
        None,
        None,
        "closed",
    ]
    assert results[2].event == AlarmEvent(1, 2)
    assert results[7].event == AlarmEvent(1, 2, 7)
    assert tracker.active_event is None


def test_replay_is_identical_without_emitting_again():
    tracker = EventTracker(window=1, required=1)
    original = tracker.step("sample", "alert", timestamp=1)
    replay = tracker.step("sample", "alert", timestamp=1)
    assert replay.replayed and replay.transition == original.transition
    assert replay.event == original.event == tracker.active_event


@pytest.mark.parametrize("sample,decision,time", [("b", "normal", 1), ("a", "abstain", 2)])
def test_order_and_changed_replay_fail_without_mutation(sample, decision, time):
    tracker = EventTracker(window=1, required=1)
    tracker.step("a", "alert", timestamp=1)
    with pytest.raises(ValueError):
        tracker.step(sample, decision, timestamp=time)
    assert tracker.active_event == AlarmEvent(1, 1)
    assert tracker.step("a", "alert", timestamp=1).replayed


def test_notification_failure_does_not_reopen_event_on_replay():
    tracker = EventTracker(window=1, required=1)
    separate = EventTracker(window=1, required=1)
    actions = []

    def process():
        actions.append("predict")
        update = tracker.step("a", "alert", timestamp=0)
        if update.replayed:
            return
        actions.append("emit")
        # A downstream notification or transport error is independent of model updates.
        raise RuntimeError("transport failed")

    with pytest.raises(RuntimeError):
        process()
    process()
    assert actions == ["predict", "emit", "predict"]
    assert tracker.active_event == AlarmEvent(1, 0)
    assert separate.active_event is None


def test_update_gating_keeps_suspect_measurements_out_of_model():
    tracker = EventTracker(window=1, required=1)
    measured_updates = []

    def process(sample, decision, time):
        update = tracker.step(sample, decision, timestamp=time)
        if decision == "normal" and not update.replayed:
            measured_updates.append(sample)
            raise RuntimeError("measurement update failed")
        return update

    assert process("a", "alert", 0).transition == "opened"
    assert process("b", "abstain", 1).transition is None
    with pytest.raises(RuntimeError, match="measurement update"):
        process("c", "normal", 2)
    assert process("c", "normal", 2).replayed
    assert measured_updates == ["c"]
