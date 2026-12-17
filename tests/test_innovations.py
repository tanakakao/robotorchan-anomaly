import numpy as np
import pytest

from robotorchan_anomaly import gaussian_innovation_scores


def test_correlated_channels_and_missing_marginals():
    y = [[2, 2], [2, np.nan], [np.nan, 2], [np.nan, np.nan]]
    mean = [[0, 0], [0, np.nan], [np.nan, 0], [np.nan, np.nan]]
    cov = [[4, 1.5], [1.5, 1]]
    out = gaussian_innovation_scores(y, mean=mean, covariance=cov)
    expected = 8 / 1.75
    np.testing.assert_allclose(out.nis, [expected, 1, 4, np.nan])
    np.testing.assert_array_equal(out.observed_count, [2, 1, 1, 0])
    np.testing.assert_allclose(
        out.nlpd,
        [
            0.5 * (expected + np.log(1.75) + 2 * np.log(2 * np.pi)),
            0.5 * (1 + np.log(4) + np.log(2 * np.pi)),
            0.5 * (4 + np.log(2 * np.pi)),
            np.nan,
        ],
    )


def test_per_row_covariance_and_ignored_unobserved_entries():
    out = gaussian_innovation_scores(
        [[1, np.nan], [1, np.nan]],
        mean=[[0, np.nan], [0, np.nan]],
        covariance=[[[1, np.nan], [np.nan, np.nan]], [[4, np.nan], [np.nan, np.nan]]],
    )
    np.testing.assert_allclose(out.nis, [1, 0.25])


@pytest.mark.parametrize(
    ("covariance", "reason"),
    [
        ([[1, 2], [0, 1]], "symmetric"),
        ([[1, 2], [2, 1]], "positive definite"),
        ([[1, np.inf], [np.inf, 1]], "finite"),
    ],
)
def test_invalid_observed_covariance_is_explicit(covariance, reason):
    with pytest.raises(ValueError, match=reason):
        gaussian_innovation_scores([[1, 1]], mean=[[0, 0]], covariance=covariance)
