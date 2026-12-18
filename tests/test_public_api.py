"""Verify the installed public API without requiring optional dependencies."""

import robotorchan_anomaly as anomaly


def test_public_exports():
    assert len(anomaly.__all__) == len(set(anomaly.__all__))
    assert anomaly.__all__ == sorted(anomaly.__all__)
    for name in anomaly.__all__:
        assert callable(getattr(anomaly, name)), name
