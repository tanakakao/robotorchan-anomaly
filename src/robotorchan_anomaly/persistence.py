"""Atomic, versioned snapshots for a tracker and its calibration reference."""

import itertools
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from .calibration import RankCalibrator
from .events import AlarmEvent, EventTracker, EventUpdate, _Sample

_SCHEMA_VERSION = 1


def _identity(
    model_id: str, feature_names: Sequence[str], score_id: str, profile_id: str
) -> dict[str, Any]:
    if isinstance(feature_names, str):
        raise ValueError("feature_names must be a sequence of names in scoring order.")
    names = list(feature_names)
    values = [model_id, score_id, profile_id, *names]
    if not names or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("Model, score, profile and feature names must be non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique.")
    return dict(model_id=model_id, feature_names=names, score_id=score_id, profile_id=profile_id)


def save_checkpoint(
    path: str | Path,
    tracker: EventTracker,
    calibrator: RankCalibrator,
    *,
    model_id: str,
    feature_names: Sequence[str],
) -> None:
    """Atomically save one stream and its sorted calibration scores in an NPZ file."""
    reference = calibrator._reference
    if reference is None:
        raise RuntimeError("Fit the calibrator before saving a checkpoint.")
    identity = _identity(model_id, feature_names, calibrator._score_id, calibrator._profile_id)
    metadata = dict(
        schema_version=_SCHEMA_VERSION,
        identity=identity,
        alpha=calibrator._alpha,
        tracker=dict(
            window=tracker._window, required=tracker._required, clear_after=tracker._clear_after
        ),
        recent=[asdict(sample) for sample in tracker._recent],
        normal_run=tracker._normal_run,
        active=asdict(tracker._active) if tracker._active is not None else None,
        next_id=tracker._next_id,
        last_update=asdict(tracker._last_update),
    )
    target = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(
                stream,
                metadata=np.frombuffer(
                    json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8
                ),
                reference=reference,
            )
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _restore_tracker(metadata: dict[str, Any]) -> EventTracker:
    tracker = EventTracker(**metadata["tracker"])
    recent = [_Sample(**sample) for sample in metadata["recent"]]
    if (
        len(recent) > tracker._window
        or len({sample.sample_id for sample in recent}) != len(recent)
        or any(a.timestamp >= b.timestamp for a, b in itertools.pairwise(recent))
    ):
        raise ValueError("Invalid checkpoint sample order or window size.")
    active = AlarmEvent(**metadata["active"]) if metadata["active"] is not None else None
    normal_run = metadata["normal_run"]
    next_id = metadata["next_id"]
    saved_update = metadata["last_update"]
    transition = saved_update["transition"]
    event = AlarmEvent(**saved_update["event"]) if saved_update["event"] is not None else None
    if (
        type(next_id) is not int
        or next_id < 1
        or type(normal_run) is not int
        or not 0 <= normal_run < tracker._clear_after
        or (normal_run and active is None)
        or (normal_run and any(s.decision != "normal" for s in recent[-normal_run:]))
        or (
            active is not None
            and (
                not recent
                or active.closed_at is not None
                or active.event_id != next_id - 1
                or active.opened_at > recent[-1].timestamp
            )
        )
        or (not recent and (next_id != 1 or event is not None))
        or saved_update["replayed"] is not False
    ):
        raise ValueError("Invalid checkpoint event state.")
    if transition == "opened" and (
        not recent
        or event is None
        or event != active
        or event.opened_at != recent[-1].timestamp
        or recent[-1].decision != "alert"
    ):
        raise ValueError("Invalid checkpoint opening transition.")
    if transition == "closed" and (
        not recent
        or active is not None
        or event is None
        or event.event_id != next_id - 1
        or event.closed_at != recent[-1].timestamp
        or recent[-1].decision != "normal"
    ):
        raise ValueError("Invalid checkpoint closing transition.")
    if transition not in (None, "opened", "closed") or (transition is None and event is not None):
        raise ValueError("Invalid checkpoint transition.")
    tracker._recent.extend(recent)
    tracker._active = active
    tracker._normal_run = normal_run
    tracker._next_id = next_id
    tracker._last_update = EventUpdate(transition, event)
    return tracker


def load_checkpoint(
    path: str | Path,
    *,
    model_id: str,
    feature_names: Sequence[str],
    score_id: str,
    profile_id: str,
) -> tuple[EventTracker, RankCalibrator]:
    """Restore a checkpoint only when the expected scoring identities match."""
    expected = _identity(model_id, feature_names, score_id, profile_id)
    try:
        with np.load(path, allow_pickle=False) as snapshot:
            encoded = snapshot["metadata"]
            reference = snapshot["reference"]
            if encoded.dtype != np.uint8 or encoded.ndim != 1 or reference.dtype != np.float64:
                raise ValueError("Invalid checkpoint array format.")
            metadata = json.loads(encoded.tobytes())
        if (
            type(metadata["schema_version"]) is not int
            or metadata["schema_version"] != _SCHEMA_VERSION
        ):
            raise ValueError("Unsupported checkpoint schema version.")
        if metadata["identity"] != expected:
            raise ValueError("Checkpoint model, feature order, score or profile does not match.")
        calibrator = RankCalibrator(
            alpha=metadata["alpha"], score_id=score_id, profile_id=profile_id
        ).fit(reference)
        return _restore_tracker(metadata), calibrator
    except (AttributeError, BadZipFile, EOFError, KeyError, TypeError) as error:
        raise ValueError("Invalid monitoring checkpoint.") from error
