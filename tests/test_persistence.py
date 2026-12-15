import os

import numpy as np
import pytest

from robotorchan_anomaly import EventTracker, RankCalibrator, load_checkpoint, save_checkpoint

IDENTITY = {"model_id": "test-model", "feature_names": ["rotation", "vibration"]}
REFERENCE = {"score_id": "mad", "profile_id": "normal-v1"}


def test_resume_mid_event_and_replay_last_open(tmp_path):
    path = tmp_path / "monitor.npz"
    tracker = EventTracker(clear_after=2)
    calibrator = RankCalibrator(alpha=0.1, **REFERENCE).fit(np.arange(99))
    tracker.step("a", "alert", timestamp=0)
    opened = tracker.step("b", "alert", timestamp=1)
    save_checkpoint(path, tracker, calibrator, **IDENTITY)
    restored, calibration = load_checkpoint(path, **IDENTITY, **REFERENCE)
    replay = restored.step("b", "alert", timestamp=1)
    assert replay.replayed and replay.event == opened.event
    for t, decision in enumerate(["abstain", "normal", "normal", "alert", "alert"], 2):
        assert restored.step(str(t), decision, timestamp=t) == tracker.step(
            str(t), decision, timestamp=t
        )
    assert restored.active_event.event_id == 2
    np.testing.assert_array_equal(
        calibration.p_values([90, 100, np.nan]), calibrator.p_values([90, 100, np.nan])
    )


def test_failed_replace_preserves_previous_generation(tmp_path, monkeypatch):
    path = tmp_path / "monitor.npz"
    tracker = EventTracker()
    calibrator = RankCalibrator(alpha=0.1, **REFERENCE).fit([1.0, 2.0])
    save_checkpoint(path, tracker, calibrator, **IDENTITY)
    original = path.read_bytes()

    def fail(*args):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail)
    tracker.step("a", "normal", timestamp=1)
    with pytest.raises(OSError, match="replace failure"):
        save_checkpoint(path, tracker, calibrator, **IDENTITY)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoint_validates_identity_and_format(tmp_path):
    path = tmp_path / "monitor.npz"
    calibrator = RankCalibrator(alpha=0.1, **REFERENCE).fit([1.0, 2.0])
    save_checkpoint(path, EventTracker(), calibrator, **IDENTITY)
    invalid = IDENTITY | {"feature_names": list(reversed(IDENTITY["feature_names"]))}
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(path, **invalid, **REFERENCE)
    with np.load(path, allow_pickle=False) as snapshot:
        encoded = (
            snapshot["metadata"].tobytes().replace(b'"schema_version": 1', b'"schema_version": 9')
        )
        scores = snapshot["reference"]
    np.savez(path, metadata=np.frombuffer(encoded, dtype=np.uint8), reference=scores)
    with pytest.raises(ValueError, match="schema version"):
        load_checkpoint(path, **IDENTITY, **REFERENCE)
