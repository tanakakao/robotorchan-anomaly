"""Reproduce waveform, change detection, and delayed-feedback checks."""

import json

import numpy as np

from robotorchan_anomaly import (
    ConfirmedNormalCalibrator,
    EventTracker,
    MADDetector,
    RankCalibrator,
    TimeInterval,
    evaluate_events,
    offline_changepoints,
    online_mean_changes,
    past_subsequence_scores,
    welch_features,
)


def waveform_example():
    rng = np.random.default_rng(215)
    sample_rate = 1024
    time = np.arange(256) / sample_rate
    normal = np.sin(2 * np.pi * 128 * time)
    waves = normal + rng.normal(0, 0.10, size=(120, time.size))
    waves[72:78] += 0.7 * np.sin(2 * np.pi * 320 * time)
    waves[78] = np.nan

    def features(rows):
        return [
            welch_features(
                wave, sample_rate=sample_rate, bands=[(100, 160), (280, 360)], segment_length=128
            )
            for wave in rows
        ]

    model = MADDetector().fit(features(waves[:25]))
    calibrator = RankCalibrator(alpha=0.05, score_id="wave-mad", profile_id="normal-0")
    calibrator.fit(model.score_samples(features(waves[25:65])))
    result = calibrator.detect(model.score_samples(features(waves[65:])))
    tracker = EventTracker()
    alarms = []
    for index, decision in enumerate(result.decision, start=65):
        update = tracker.step(str(index), decision, timestamp=(index + 1) * 0.25)
        if update.transition == "opened":
            alarms.append(update.event)
    evaluation = evaluate_events(
        alarms,
        normal_intervals=[TimeInterval(66 * 0.25, 73 * 0.25), TimeInterval(79 * 0.25, 121 * 0.25)],
        fault_intervals=[TimeInterval(73 * 0.25, 79 * 0.25)],
    )
    assert len(evaluation.matches) == 1
    assert result.decision[78 - 65] == "abstain"
    return {
        "fault_events_detected": len(evaluation.matches),
        "delay_seconds": evaluation.matches[0].delay_seconds,
        "false_alarm_events": len(evaluation.false_alarm_ids),
        "abstentions": int(np.count_nonzero(result.decision == "abstain")),
    }


def subsequence_example():
    rng = np.random.default_rng(311)
    motif = np.sin(2 * np.pi * np.arange(8) / 8)
    values = np.tile(motif, 20) + rng.normal(0, 0.015, size=160)
    values[64:72] *= 3
    values[120:128] = [-0.8, -0.8, 0.9, 0.9, -0.75, 1.0, 1.0, -0.7]
    values[96:98] = np.nan
    scores = {
        mode: past_subsequence_scores(values, window=8, lookback=40, normalize=normalize)
        for mode, normalize in [("shape", True), ("amplitude", False)]
    }
    return {
        mode: {
            "normal_median": float(np.nanmedian(score[15:64])),
            "amplitude_window_score": float(score[71]),
            "shape_window_score": float(score[127]),
            "missing_query_has_no_score": bool(np.isnan(score[97])),
        }
        for mode, score in scores.items()
    }


def changes_example():
    rng = np.random.default_rng(127)
    signal = np.r_[np.zeros(128), np.ones(128)] + rng.normal(0, 0.025, 256)
    offline = offline_changepoints(signal, penalty=3)
    observed = signal.copy()
    observed[110:117] = np.nan
    notices = online_mean_changes(observed)
    assert offline.tolist() == [128]
    assert notices.size and notices[0] >= 128
    return {
        "true_boundary": 128,
        "estimated_retrospective_boundaries": offline.tolist(),
        "online_notification_indices": notices.tolist(),
        "online_delay_samples": int(notices[0] - 128),
    }


def adaptation_example():
    rng = np.random.default_rng(211)
    reference = rng.uniform(0.02, 0.16, 40)
    scores = np.r_[rng.uniform(0.02, 0.16, 60), rng.uniform(0.70, 1.1, 150)]
    fault_start, fault_end = 126, 166
    scores[fault_start:fault_end] = rng.uniform(2.5, 3.0, fault_end - fault_start)
    scores[102:105] = np.nan
    delay = 4
    result = {}
    for mode in ("fixed", "unconditional", "confirmed_normal"):
        config = dict(alpha=0.05, score_id="simulated-residual", profile_id="rig")
        if mode == "fixed":
            model = RankCalibrator(**config).fit(reference)
        else:
            model = ConfirmedNormalCalibrator(
                reference, **config, reference_size=40, max_pending=64
            )
        decisions = []
        for i, score in enumerate(scores):
            if mode == "fixed":
                decision = model.detect([score]).decision[0]
            else:
                if i >= delay:
                    earlier = i - delay
                    model.confirm(
                        str(earlier),
                        observed_at=earlier,
                        available_at=i,
                        is_normal=mode == "unconditional" or not fault_start <= earlier < fault_end,
                    )
                decision = model.detect(str(i), score, timestamp=i).decision[0]
            decisions.append(decision)
        result[mode] = {
            "normal_alerts_after_condition_change": (
                decisions[60:fault_start] + decisions[fault_end:]
            ).count("alert"),
            "fault_points_alerted": decisions[fault_start:fault_end].count("alert"),
            "fault_points": fault_end - fault_start,
            "abstentions": decisions.count("abstain"),
        }
    return result


def main():
    print(
        json.dumps(
            {
                "waveform": waveform_example(),
                "subsequence": subsequence_example(),
                "changes": changes_example(),
                "adaptation": adaptation_example(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
