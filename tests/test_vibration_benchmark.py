import json

import numpy as np
import pytest
from scipy.io import savemat

from benchmarks.cwru import convert
from benchmarks.vibration import evaluate, waveform_features


def test_vibration_features():
    t = np.arange(4096) / 12000
    wave = np.sin(2 * np.pi * 1000 * t)
    features = waveform_features(wave, 12000)
    assert features.shape == (2, 10)
    assert np.allclose(features[:, 0], 1 / np.sqrt(2), atol=0.01)
    with pytest.raises(ValueError):
        waveform_features(wave[:10], 12000)


def test_recording_benchmark(tmp_path):
    rng = np.random.default_rng(13)
    rows = []
    for index, (split, fault) in enumerate(
        [("fit", False), ("calibration", False), ("test", False), ("test", True)]
    ):
        name = f"{index}.mat"
        wave = rng.normal(size=2048 * 24) * (5 if fault else 1)
        savemat(tmp_path / name, {"X001_DE_time": wave[:, None]})
        rows.append({"file": name, "sample_rate": 12000, "split": split, "fault": fault})
    output = tmp_path / "converted"
    manifest = json.loads(convert(rows, tmp_path, output).read_text())
    result = evaluate(manifest, output)
    assert set(result) == {"mad", "isolation_forest", "pca_spe", "pca_t2"}
    assert result["mad"]["test_windows"] == 48
    assert result["mad"]["average_precision"] > 0.9
    with pytest.raises(ValueError, match="duplicate"):
        evaluate([*manifest, manifest[0]], output)
    with pytest.raises(ValueError, match="Duplicate"):
        convert([*rows, rows[0]], tmp_path, output)
