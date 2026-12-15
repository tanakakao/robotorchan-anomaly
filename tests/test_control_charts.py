import numpy as np

from robotorchan_anomaly import cusum, ewma


def test_ewma_reference_and_missing_no_update():
    np.testing.assert_allclose(ewma([2, np.nan, 4, 0], smoothing=0.5), [1, np.nan, 2.5, 1.25])


def test_two_sided_cusum_reference_and_missing_no_update():
    upper, lower = cusum([1, 1, np.nan, -2, -2, 0], allowance=0.5)
    np.testing.assert_allclose(upper, [0.5, 1, np.nan, 0, 0, 0])
    np.testing.assert_allclose(lower, [0, 0, np.nan, 1.5, 3, 2.5])
