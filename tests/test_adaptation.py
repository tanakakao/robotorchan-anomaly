import numpy as np
import pytest

from robotorchan_anomaly import ConfirmedNormalCalibrator


def _monitor(max_pending=8):
    return ConfirmedNormalCalibrator(
        np.arange(4),
        alpha=0.25,
        score_id="mad",
        profile_id="rig",
        reference_size=4,
        max_pending=max_pending,
    )


def test_normal_confirmation_only_changes_future_decisions():
    monitor = _monitor()
    first = monitor.detect("a", 5, timestamp=1)
    before = monitor.detect("b", 5, timestamp=2)
    assert first.decision[0] == before.decision[0] == "alert"
    assert monitor.confirm("a", observed_at=1, is_normal=True, available_at=2.5)
    after = monitor.detect("c", 5, timestamp=3)
    assert after.p_value[0] == 0.4
    assert after.decision[0] == "normal"
    assert first.p_value[0] == before.p_value[0] == 0.2
    assert not monitor.confirm("b", observed_at=2, is_normal=False, available_at=3)
    assert not monitor.confirm("a", observed_at=1, is_normal=True, available_at=3)


def test_missing_out_of_support_and_eviction_cannot_update():
    monitor = _monitor(max_pending=1)
    missing = monitor.detect("a", np.nan, timestamp=1)
    outside = monitor.detect("b", 40, support="out_of_support", timestamp=2)
    monitor.detect("reused", 10, timestamp=3)
    monitor.detect("reused", 6, timestamp=4)
    assert missing.reason[0] == "missing_score"
    assert outside.reason[0] == "out_of_support"
    for identifier, instant in (("a", 1), ("b", 2), ("reused", 3)):
        assert not monitor.confirm(identifier, observed_at=instant, is_normal=True, available_at=5)
    assert monitor.confirm("reused", observed_at=4, is_normal=True, available_at=5)
    assert monitor.detect("later", 7, timestamp=5).decision[0] == "alert"


def test_future_labels_and_out_of_order_arrivals_are_rejected():
    monitor = _monitor()
    monitor.detect("a", 5, timestamp=1)
    with pytest.raises(ValueError, match="arrival order"):
        monitor.confirm("a", observed_at=1, is_normal=True, available_at=0)
    assert monitor.confirm("a", observed_at=1, is_normal=True, available_at=2)
    with pytest.raises(ValueError, match="timestamp order"):
        monitor.detect("b", 5, timestamp=1.5)
