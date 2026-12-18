"""Evaluate measured vibration recordings without overlapping recording splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.metrics import average_precision_score

from robotorchan_anomaly import RankCalibrator

from .scorers import classical, secom_conditional_scorer


def waveform_features(wave, sample_rate, window=2048):
    wave = np.asarray(wave, dtype=float)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Expected a finite one-dimensional recording.")
    if sample_rate <= 0 or window < 32 or len(wave) < window:
        raise ValueError("Invalid sampling rate or window.")
    blocks = wave[:len(wave) // window * window].reshape(-1, window)
    frequency, power = welch(blocks, fs=sample_rate, nperseg=min(512, window), axis=1)
    bands = [
        power[:, (frequency >= a) & (frequency < b)].sum(axis=1)
        for a, b in zip(np.linspace(0, sample_rate / 2, 9)[:-1],
                        np.linspace(0, sample_rate / 2, 9)[1:], strict=True)
    ]
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    peak = np.max(np.abs(blocks), axis=1)
    return np.column_stack((rms, peak, *bands))


def evaluate(manifest, root, *, include_gp=False):
    """Manifest rows identify independent recordings, not individual windows."""
    groups = {"fit": [], "calibration": [], "test": []}
    seen = set()
    for row in manifest:
        path = root / row["path"]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"] or digest in seen:
            raise ValueError("Recording checksum mismatch or duplicate recording.")
        seen.add(digest)
        split = row["split"]
        fault = row["fault"]
        if not isinstance(fault, bool) or (split != "test" and fault):
            raise ValueError("Fit and calibration must contain normal recordings only.")
        wave = np.load(path, allow_pickle=False)
        groups[split].append((waveform_features(wave, row["sample_rate"]), fault))
    if len({row["sample_rate"] for row in manifest}) != 1:
        raise ValueError("Recordings must share a sampling rate; resample explicitly first.")
    if not all(groups.values()):
        raise ValueError("Independent fit, calibration and test recordings are required.")
    train = np.concatenate([x for x, _ in groups["fit"]])
    cal = np.concatenate([x for x, _ in groups["calibration"]])
    test = np.concatenate([x for x, _ in groups["test"]])
    labels = np.concatenate([np.full(len(x), y) for x, y in groups["test"]])
    if len(np.unique(labels)) != 2:
        raise ValueError("Test recordings must include normal and fault conditions.")
    methods = ["mad", "isolation_forest", "pca_spe", "pca_t2"]
    if include_gp:
        methods.extend(["conditional_ridge", "conditional_gp_z"])
    results = {}
    for method in methods:
        scorer = (
            secom_conditional_scorer(method, train, 13)
            if method.startswith("conditional_") else classical(method, train, 13)
        )
        reference = scorer(cal)
        scores = scorer(test)
        calibrator = RankCalibrator(alpha=0.05, score_id=method, profile_id="vibration-v1")
        calibrator.fit(reference[np.isfinite(reference)])
        result = calibrator.detect(scores)
        finite = np.isfinite(scores)
        alerts = result.decision == "alert"
        results[method] = {
            "average_precision": float(average_precision_score(labels[finite], scores[finite]))
            if finite.any() and len(np.unique(labels[finite])) == 2 else None,
            "recall": float(alerts[labels].mean()),
            "false_alarm_fraction": float(alerts[~labels].mean()),
            "abstention_fraction": float((result.decision == "abstain").mean()),
            "test_recordings": len(groups["test"]),
            "test_windows": len(test),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--gp", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(json.dumps(evaluate(rows, args.manifest.parent, include_gp=args.gp), indent=2))


if __name__ == "__main__":
    main()
