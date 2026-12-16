from math import log, tau

import numpy as np
import pytest

from robotorchan_anomaly import gaussian_observation_score


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("absolute_residual", [[2.0, 3.0], [np.nan, 0.0]]),
        ("absolute_z", [[1.0, 1.0], [np.nan, 0.0]]),
        (
            "nlpd",
            [
                [(log(tau * 4) + 1) / 2, (log(tau * 9) + 1) / 2],
                [np.nan, log(tau * 0.01) / 2],
            ],
        ),
    ],
)
def test_gaussian_scores_are_elementwise_and_keep_missing_values(method, expected):
    y = np.array([[3, 5], [np.nan, 1]], dtype=np.float32)
    mean = np.array([[1, 2], [0, 1]], dtype=np.float32)
    variance = np.array([[4, 9], [1, 0.01]], dtype=np.float32)
    scores = gaussian_observation_score(y, mean=mean, variance=variance, method=method)
    assert scores.dtype == np.float32
    np.testing.assert_allclose(scores, expected, rtol=1e-6)
    single = gaussian_observation_score(y[:1], mean=mean[:1], variance=variance[:1], method=method)
    np.testing.assert_array_equal(single, scores[:1])


@pytest.mark.parametrize(
    ("y", "mean", "variance", "message"),
    [
        ([1, 2], [[1, 2]], [2, 2], "same shape"),
        ([1], [0], [0], "strictly positive"),
        ([1], [0], [-1], "strictly positive"),
        ([1], [0], [np.nan], "strictly positive"),
        ([np.inf], [0], [1], "cannot be infinite"),
        ([1], [np.nan], [1], "mean must be finite"),
        ([1j], [0], [1], "real numeric"),
    ],
)
def test_gaussian_scores_reject_invalid_inputs(y, mean, variance, message):
    with pytest.raises(ValueError, match=message):
        gaussian_observation_score(y, mean=mean, variance=variance)
