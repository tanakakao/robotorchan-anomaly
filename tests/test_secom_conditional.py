import numpy as np
import pytest

from benchmarks.scorers import secom_conditional_scorer


def test_conditional_ridge_excludes_target_and_preserves_missing():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(80, 3))
    x[:, 0] = 2 * x[:, 1] + rng.normal(0, 0.1, len(x))
    score = secom_conditional_scorer("conditional_ridge", x, 19)
    query = x[:4].copy()
    original = score(query)
    query[0, 0] += 100
    query[1, 0] = np.nan
    query[2, 1:] = np.nan
    changed = score(query)
    assert changed[0] > original[0] + 90
    assert np.isnan(changed[1:3]).all()
    assert changed[3] == pytest.approx(original[3])
