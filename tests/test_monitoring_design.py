import numpy as np
import pytest

from robotorchan_anomaly import (
    MonitoringStream,
    RankCalibrator,
    TimeInterval,
    evaluate_monitoring_design,
)


def test_monitoring_design_aggregates_independent_exposure_and_events():
    rank = RankCalibrator(alpha=0.05, score_id="z", profile_id="fixture").fit(np.zeros(99))
    first = MonitoringStream(
        np.arange(8) * 60,
        [10, 10, 0, 0, 10, 10, 0, 0],
        [TimeInterval(0, 240)], [TimeInterval(240, 480)],
    )
    second = MonitoringStream(
        np.arange(4) * 60,
        [0, 0, np.nan, 0],
        [TimeInterval(0, 120)], [TimeInterval(120, 240)],
    )
    result = evaluate_monitoring_design(rank, [first, second], window=1, required=1, clear_after=1)
    assert result.recall == 0.5
    assert result.precision == 0.5
    assert result.false_alarms_per_hour == 10
    assert result.abstention_rate == pytest.approx(1 / 12)
    assert result.mean_detection_delay == 0
    assert len(result.evaluations) == 2


def test_monitoring_design_undefined_metrics_and_support():
    rank = RankCalibrator(alpha=0.05, score_id="z", profile_id="fixture").fit(np.zeros(99))
    stream = MonitoringStream(
        [0, 60], [10, 10], [], [], support="out_of_support"
    )
    result = evaluate_monitoring_design(rank, [stream])
    assert result.abstention_rate == 1
    assert result.recall is None and result.precision is None
    assert result.false_alarms_per_hour is None and result.mean_detection_delay is None
    with pytest.raises(ValueError, match="increasing"):
        evaluate_monitoring_design(rank, [MonitoringStream([1, 0], [0, 0], [], [])])
    with pytest.raises(ValueError, match="align"):
        evaluate_monitoring_design(rank, [MonitoringStream([0, 1], [0], [], [])])
