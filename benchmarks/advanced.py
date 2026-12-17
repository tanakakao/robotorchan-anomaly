"""Compare advanced anomaly scores without adding runtime dependencies."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pyod.models.auto_encoder import AutoEncoder
from pyod.models.ecod import ECOD
from scipy.stats import genpareto
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from robotorchan_anomaly import ConfirmedNormalCalibrator, MADDetector, RankCalibrator, pca_scores

ALPHA = 0.02


def tabular(rng, n, *, fault=False):
    x = rng.uniform(-1, 1, (n, 2))
    y = x[:, 0] ** 2 + 0.4 * x[:, 1] + rng.normal(0, 0.07, n)
    if fault:
        y = y + rng.choice([-0.3, 0.3], n)
    return np.column_stack((x, y, x[:, 0] * x[:, 1] + rng.normal(0, 0.05, n)))


def image_features(rng, n, *, fault=False):
    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    slopes = rng.normal(0, 0.2, (n, 2, 1, 1))
    images = (
        rng.normal(0.4, 0.1, (n, 1, 1))
        + slopes[:, 0] * x
        + slopes[:, 1] * y
        + rng.normal(0, 0.035, (n, 8, 8))
    )
    if fault:
        for row, location in enumerate(rng.integers(0, 7, (n, 2))):
            i, j = location
            images[row, i : i + 2, j : j + 2] += 0.19
    return np.column_stack(
        (
            *(images[:, i : i + 4, j : j + 4].mean(axis=(1, 2)) for i in (0, 4) for j in (0, 4)),
            np.abs(np.diff(images, axis=1)).mean(axis=(1, 2)),
            np.abs(np.diff(images, axis=2)).mean(axis=(1, 2)),
        )
    )


def audio_features(rng, n, *, fault=False):
    time = np.arange(128) / 128
    bins = rng.integers(6, 13, (n, 1))
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    waves = rng.uniform(0.7, 1.3, (n, 1)) * np.sin(2 * np.pi * bins * time + phase)
    waves += rng.normal(0, 0.10, waves.shape)
    if fault:
        waves += 0.10 * np.sin(2 * np.pi * 31 * time + phase)
    power = (np.abs(np.fft.rfft(waves, axis=1)) / waves.shape[1]) ** 2
    return np.column_stack(
        (
            *(
                np.log1p(100 * power[:, lo:hi].sum(axis=1))
                for lo, hi in ((4, 9), (9, 14), (15, 23), (27, 36))
            ),
            np.sqrt(np.mean(waves**2, axis=1)),
            np.max(np.abs(waves), axis=1),
        )
    )


def tail_values(reference, scores):
    """Peaks-over-threshold survival estimate fitted on normal scores only."""
    threshold = np.quantile(reference, 0.85)
    excess = reference[reference > threshold] - threshold
    if len(excess) < 40:
        raise ValueError("EVT comparison requires at least 40 strict exceedances")
    shape, _, scale = genpareto.fit(excess, floc=0)
    if not np.isfinite([shape, scale]).all() or scale <= 0:
        raise ValueError("Failed to fit an EVT tail")
    tail = np.ones_like(scores)
    above = scores > threshold
    tail[above] = (
        len(excess)
        / len(reference)
        * genpareto.sf(scores[above] - threshold, shape, loc=0, scale=scale)
    )
    return tail, {"threshold": float(threshold), "exceedances": len(excess), "shape": float(shape)}


def summarize(labels, scores, alarms):
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "false_alerts": int(np.count_nonzero(alarms & ~labels)),
        "fault_alerts": int(np.count_nonzero(alarms & labels)),
    }


def evaluate(seed, scenario, make_features):
    rng = np.random.default_rng(seed)
    train = make_features(rng, 256)
    calibration = make_features(rng, 399)
    test = np.concatenate((make_features(rng, 160), make_features(rng, 80, fault=True)))
    truth = np.arange(len(test)) >= 160
    standardized = StandardScaler().fit(train)
    z_train = standardized.transform(train)
    pca = PCA(n_components=2, svd_solver="full").fit(z_train)
    mad = MADDetector().fit(train)
    ecod = ECOD(n_jobs=1).fit(z_train)
    deep = AutoEncoder(
        device="cpu",
        verbose=0,
        random_state=seed,
        epoch_num=25,
        batch_size=32,
        hidden_neuron_list=[16, 3],
        batch_norm=False,
        dropout_rate=0,
    ).fit(z_train)

    def ecod_singletons(rows):
        return np.array([ecod.decision_function(row[None, :])[0] for row in rows])

    data = {}
    for name, score, preprocess in [
        ("MAD", mad.score_samples, lambda x: x),
        ("PCA SPE", lambda x: pca_scores(pca, x)[1], standardized.transform),
        ("PyOD ECOD, single-row", ecod_singletons, standardized.transform),
        ("PyOD autoencoder", deep.decision_function, standardized.transform),
    ]:
        reference = score(preprocess(calibration))
        scores = score(preprocess(test))
        rank = RankCalibrator(alpha=ALPHA, score_id=name, profile_id=scenario).fit(reference)
        data[name] = summarize(truth, scores, rank.detect(scores).decision == "alert")
        if name == "MAD":
            tail, fit = tail_values(reference, scores)
            data["MAD + EVT"] = summarize(truth, scores, tail <= ALPHA) | fit
        if name == "PyOD ECOD, single-row":
            batch = ecod.decision_function(preprocess(test))
            data[name]["changed_rows_in_batch"] = int(
                np.count_nonzero(~np.isclose(batch, scores, rtol=1e-9, atol=1e-12))
            )
    return data


def drift(seed):
    rng = np.random.default_rng(seed)
    reference = rng.lognormal(0, 0.3, 399)
    scores = rng.lognormal(0, 0.3, 480)
    scores[120:] *= 1.35
    fault = (np.arange(480) >= 300) & (np.arange(480) < 340)
    scores[fault] *= 1.8
    kwargs = {"alpha": ALPHA, "score_id": "signal", "profile_id": "drift"}
    fixed = RankCalibrator(**kwargs).fit(reference)
    adaptive = ConfirmedNormalCalibrator(
        reference, **kwargs, reference_size=len(reference), max_pending=32
    )
    fixed_alert = fixed.detect(scores).decision == "alert"
    adaptive_alert = np.zeros(len(scores), dtype=bool)
    for i, score in enumerate(scores):
        delayed = i - 4
        if delayed >= 0:
            adaptive.confirm(
                str(delayed), observed_at=delayed, is_normal=not fault[delayed], available_at=i
            )
        adaptive_alert[i] = adaptive.detect(str(i), score, timestamp=i).decision[0] == "alert"
    after_shift = np.arange(len(scores)) >= 120
    return {
        name: {
            "false_alerts_after_shift": int(np.count_nonzero(alerts & ~fault & after_shift)),
            "fault_alerts": int(np.count_nonzero(alerts & fault)),
        }
        for name, alerts in [("fixed", fixed_alert), ("confirmed normal", adaptive_alert)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    cases = {"table": tabular, "image features": image_features, "audio features": audio_features}
    report = {
        "protocol": 1,
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in ("numpy", "scipy", "scikit-learn", "pyod", "torch", "robotorchan-anomaly")
        },
        "alpha": ALPHA,
        "samples_per_seed": {"fit": 256, "calibration": 399, "normal_test": 160, "fault_test": 80},
        "cases": [
            {"seed": i, "scenario": label, "methods": evaluate(i, label, features)}
            for i in range(args.seeds)
            for label, features in cases.items()
        ],
        "drift": [{"seed": i, "methods": drift(i)} for i in range(args.seeds)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
