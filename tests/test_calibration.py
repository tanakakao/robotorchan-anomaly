import numpy as np
import pytest

from robotorchan_anomaly import RankCalibrator


def calibrator(alpha=0.01):
    return RankCalibrator(alpha=alpha, score_id="mad-v1", profile_id="machine-a")


def test_ties_and_reference_isolation():
    reference = np.array([1.0, 2.0, 2.0, 3.0])
    fitted = calibrator(alpha=0.2).fit(reference)
    reference[:] = -20
    result = fitted.detect([2.0, 4.0], score_id="mad-v1", profile_id="machine-a")
    np.testing.assert_array_equal(result.p_value, [0.8, 0.2])
    assert result.decision.tolist() == ["normal", "alert"]
    result.score[:] = -100
    np.testing.assert_array_equal(fitted.p_values([2.0, 4.0]), [0.8, 0.2])


@pytest.mark.parametrize(
    ("size", "p_value", "decision", "reason"),
    [(49, 0.02, "abstain", "insufficient_calibration"), (99, 0.01, "alert", "")],
)
def test_resolution_boundary(size, p_value, decision, reason):
    result = calibrator().fit(np.arange(size)).detect([size])
    assert result.p_value[0] == p_value
    assert result.decision[0] == decision
    assert result.reason[0] == reason


def test_support_and_missing_score_are_separate():
    result = (
        calibrator()
        .fit(np.arange(199))
        .detect(
            [300, np.nan, 300, 0],
            support=["out_of_support", "in_support", "unknown", "in_support"],
        )
    )
    assert result.decision.tolist() == ["abstain", "abstain", "alert", "normal"]
    assert result.reason.tolist() == ["out_of_support", "missing_score", "", ""]
    assert result.score[0] == 300
    assert np.isnan(result.p_value[1])
    assert result.support.tolist() == ["out_of_support", "in_support", "unknown", "in_support"]


@pytest.mark.parametrize("invalid", [[], [np.nan], [np.inf], [-np.inf], [[1.0]]])
def test_invalid_fit_keeps_previous_reference(invalid):
    fitted = calibrator().fit(np.arange(99))
    with pytest.raises(ValueError):
        fitted.fit(invalid)
    assert fitted.detect([100]).decision[0] == "alert"


@pytest.mark.parametrize("kwargs", [{"score_id": "other"}, {"profile_id": "other"}])
def test_wrong_reference_identifiers_are_rejected(kwargs):
    with pytest.raises(ValueError, match="identifier"):
        calibrator().fit(np.arange(99)).detect([100], **kwargs)


def test_invalid_support_and_infinite_scoring():
    fitted = calibrator().fit([1, 2, 3])
    with pytest.raises(ValueError, match="support"):
        fitted.detect([1.0], support="out-of-range")
    with pytest.raises(ValueError, match=r"shape|match"):
        fitted.detect([1.0], support=["in_support", "unknown"])
    with pytest.raises(ValueError, match="Infinite"):
        fitted.p_values([np.inf])
    assert fitted.detect([]).decision.size == 0
