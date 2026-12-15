"""Replay a short monitoring stream and resume from a checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robotorchan_anomaly import (
    EventTracker,
    MADDetector,
    RankCalibrator,
    TimeInterval,
    decision_coverage,
    evaluate_events,
    load_checkpoint,
    save_checkpoint,
)

IDENTITY = {"model_id": "mad-fit-v1", "feature_names": ["vibration"]}
REFERENCE = {"score_id": "mad", "profile_id": "replay-v1"}


def main():
    rng = np.random.default_rng(42)
    scorer = MADDetector().fit(rng.normal(size=(128, 1)))
    calibrator = RankCalibrator(alpha=0.01, **REFERENCE)
    calibrator.fit(scorer.score_samples(rng.normal(size=(199, 1))))
    stream = [0.0, 8.0, 9.0, np.nan, 0.1, 0.0, -0.1, 0.0]
    tracker = EventTracker()
    opened_events = []
    decisions = []

    with TemporaryDirectory() as directory:
        path = Path(directory) / "monitor.npz"
        for time, measurement in enumerate(stream):
            score = scorer.score_samples([[measurement]])
            decision = calibrator.detect(score, **REFERENCE).decision[0]
            update = tracker.step(str(time), decision, timestamp=time)
            decisions.append(decision)
            if update.transition == "opened" and not update.replayed:
                opened_events.append(update.event)
            if update.transition is not None and not update.replayed:
                print(update.transition, update.event)
            if time == 2:
                save_checkpoint(path, tracker, calibrator, **IDENTITY)
                tracker, calibrator = load_checkpoint(path, **IDENTITY, **REFERENCE)
                assert tracker.step(str(time), decision, timestamp=time).replayed

    result = evaluate_events(
        opened_events,
        normal_intervals=[TimeInterval(0, 1), TimeInterval(4, 8)],
        fault_intervals=[TimeInterval(1, 3)],
    )
    print("Detection delay (s):", result.matches[0].delay_seconds)
    print("False alarms per normal hour:", result.false_alarms_per_hour)
    print("Abstention rate:", decision_coverage(decisions).abstention_rate)


if __name__ == "__main__":
    main()
