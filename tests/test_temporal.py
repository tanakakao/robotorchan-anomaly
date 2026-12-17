import numpy as np
import pytest

from robotorchan_anomaly import (
    offline_changepoints,
    online_mean_changes,
    past_subsequence_scores,
    welch_features,
)


@pytest.mark.parametrize("normalize", [True, False])
def test_subsequence_scores_only_use_nonoverlapping_past(normalize):
    pytest.importorskip("stumpy")
    pattern = np.array([0.0, 1.0, 2.0, -1.0])
    signal = np.tile(pattern, 4)
    signal[8:12] *= 4
    scores = past_subsequence_scores(signal, window=4, lookback=8, normalize=normalize)
    prefix = past_subsequence_scores(signal[:12], window=4, lookback=8, normalize=normalize)
    np.testing.assert_allclose(prefix, scores[:12], atol=1e-6, equal_nan=True)
    assert np.isnan(scores[:7]).all()
    assert scores[7] == pytest.approx(0.0, abs=1e-6)
    if normalize:
        assert scores[11] == pytest.approx(0.0, abs=1e-6)
    else:
        assert scores[11] > 5.0
    signal[8] = np.nan
    missing = past_subsequence_scores(signal, window=4, lookback=8, normalize=normalize)
    assert np.isnan(missing[8:12]).all()


def test_pelt_reports_internal_boundaries_only_and_can_use_multiple_channels():
    pytest.importorskip("ruptures")
    signal = np.repeat(np.array([[0, 0], [1, 2]], dtype=float), 32, axis=0)
    np.testing.assert_array_equal(offline_changepoints(signal, penalty=2), [32])
    assert not offline_changepoints(np.zeros(20), penalty=2).size
    with pytest.raises(ValueError, match="finite"):
        offline_changepoints([0, 1, np.nan, 1], penalty=2)


def test_adwin_keeps_original_timeline_and_never_looks_ahead():
    pytest.importorskip("river")
    signal = np.r_[np.zeros(128), np.ones(128)]
    signal[100] = np.nan
    full = online_mean_changes(signal)
    assert full.size
    assert full[0] > 128
    cutoff = full[0] + 2
    np.testing.assert_array_equal(online_mean_changes(signal[:cutoff]), full[full < cutoff])
    compact = online_mean_changes(signal[np.isfinite(signal)])
    np.testing.assert_array_equal(full, compact + 1)


def test_welch_power_units_and_missing_window():
    pytest.importorskip("scipy.signal")
    wave = np.sin(2 * np.pi * 128 * np.arange(512) / 1024)
    options = dict(sample_rate=1024, bands=[(100, 160), (230, 300)], segment_length=256)
    np.testing.assert_allclose(welch_features(wave, **options), [np.sqrt(0.5), 0.5, 0], atol=1e-12)
    wave[40] = np.nan
    assert np.isnan(welch_features(wave, **options)).all()
    with pytest.raises(ValueError, match="frequency bin"):
        welch_features(wave, **(options | {"bands": [(1, 2)]}))
