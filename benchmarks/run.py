"""Run reproducible Phase 4 comparisons from the repository checkout."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from functools import partial
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import average_precision_score

from robotorchan_anomaly import (
    EventTracker,
    MADDetector,
    RankCalibrator,
    decision_coverage,
    evaluate_events,
)

from .datasets import (
    CORE_SHA,
    REFERENCE_SEEDS,
    SECOM_CUTS,
    SECOM_SHA256,
    SECOM_URL,
    TICK_SECONDS,
    download_secom,
    load_secom,
    synthetic_reference,
    synthetic_stream,
)
from .scorers import (
    GP_METHODS,
    SECOM_GP_METHODS,
    SECOM_METHODS,
    SECOM_SUPERVISED_METHODS,
    SYNTHETIC_METHODS,
    secom_conditional_scorer,
    secom_scorer,
    secom_supervised_scorer,
    synthetic_scorer,
)

ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10)
FIXED_ALPHA = 0.02
EVENT_BUDGET = 0.5
PRODUCT_BUDGET = 20.0
ROW_FIELDS = (
    "suite",
    "scenario",
    "seed",
    "method",
    "operating_point",
    "row",
    "label",
    "score",
    "p_value",
    "support",
    "decision",
    "reason",
)


def _judge(calibration, scores, alpha, model, support="unknown"):
    return (
        RankCalibrator(alpha=alpha, score_id=model, profile_id="normal-v1")
        .fit(calibration[np.isfinite(calibration)])
        .detect(scores, support=support)
    )


def _event_metrics(result, stream):
    tracker = EventTracker()
    alarms = []
    for row, decision in enumerate(result.decision):
        update = tracker.step(str(row), decision, timestamp=float(row * TICK_SECONDS))
        if update.transition == "opened":
            alarms.append(update.event)
    metrics = evaluate_events(
        alarms, normal_intervals=stream.normal_intervals, fault_intervals=stream.fault_intervals
    )
    covered = decision_coverage(result.decision, durations_seconds=[TICK_SECONDS] * len(stream.y))
    return dict(
        false_alarm_count=len(metrics.false_alarm_ids),
        normal_seconds=metrics.normal_seconds,
        false_alarms_per_hour=metrics.false_alarms_per_hour,
        detected=len(metrics.matches),
        missed=len(metrics.missed_faults),
        recall=metrics.recall,
        precision=metrics.precision,
        duplicate_count=len(metrics.duplicate_alarm_ids),
        unlabeled_count=len(metrics.unlabeled_alarm_ids),
        delays_seconds=[match.delay_seconds for match in metrics.matches],
        abstention_rate=covered.abstention_rate,
        scorable_seconds=covered.scorable_seconds,
    )


def _product_metrics(result, fault):
    alerts = result.decision == "alert"
    fp = int(np.count_nonzero(alerts & ~fault))
    tp = int(np.count_nonzero(alerts & fault))
    normal = int(np.count_nonzero(~fault))
    positives = int(np.count_nonzero(fault))
    return dict(
        false_alarm_count=fp,
        normal_products=normal,
        false_alarms_per_1000_products=1000 * fp / normal,
        detected=tp,
        missed=positives - tp,
        recall=tp / positives if positives else None,
        precision=tp / (fp + tp) if fp + tp else None,
        abstention_rate=decision_coverage(result.decision).abstention_rate,
    )


def _choose(candidate_metrics, rate_key, budget):
    feasible = [
        (alpha, metric)
        for alpha, metric in candidate_metrics
        if metric[rate_key] is not None and metric[rate_key] <= budget
    ]
    if not feasible:
        return None, None
    return max(feasible, key=lambda item: (item[1]["recall"] or 0, -item[1][rate_key], item[0]))


def _ap(scores, labels):
    valid = np.isfinite(scores)
    return (
        float(average_precision_score(labels[valid], scores[valid]))
        if (valid.any() and len(np.unique(labels[valid])) == 2)
        else None
    )


def _record_pair(
    score_rows,
    run,
    calibration,
    selection_scores,
    test_scorer,
    test_labels,
    selection_support,
    test_support,
    selection_eval,
    test_eval,
    rate_key,
    budget,
):
    method = run["method"]
    choices = [
        (
            alpha,
            selection_eval(_judge(calibration, selection_scores, alpha, method, selection_support)),
        )
        for alpha in ALPHAS
    ]
    alpha, selection = _choose(choices, rate_key, budget)
    # Evaluate once the operating point is frozen.
    test_scores = test_scorer()
    point_ap = _ap(test_scores, test_labels)
    for name, threshold in (("fixed_alpha", FIXED_ALPHA), ("matched_budget", alpha)):
        entry = dict(run, operating_point=name, alpha=threshold, point_ap=point_ap)
        if threshold is None:
            yield dict(entry, status="budget_unavailable", reason="no feasible selection threshold")
            continue
        result = _judge(calibration, test_scores, threshold, method, test_support)
        for i, (score, p, status, decision, reason) in enumerate(
            zip(
                result.score,
                result.p_value,
                result.support,
                result.decision,
                result.reason,
                strict=True,
            )
        ):
            score_rows.writerow(
                [
                    run["suite"],
                    run["scenario"],
                    run["seed"],
                    method,
                    name,
                    i,
                    int(test_labels[i]),
                    score,
                    p,
                    status,
                    decision,
                    reason,
                ]
            )
        yield dict(
            entry,
            status="ok",
            selection_rate=selection[rate_key] if name == "matched_budget" else None,
            **test_eval(result),
        )


def synthetic_runs(score_rows, seeds, include_gp):
    methods = (*SYNTHETIC_METHODS, *GP_METHODS) if include_gp else SYNTHETIC_METHODS
    for seed in seeds:
        rng = np.random.default_rng(seed)
        train_x, train_y = synthetic_reference(rng, 160)
        cal_x, cal_y = synthetic_reference(rng, 399)
        streams = {
            name: (synthetic_stream(rng, shifted=shift), synthetic_stream(rng, shifted=shift))
            for name, shift in (("known_conditions", False), ("high_speed_ood", True))
        }
        for method in methods:
            try:
                started = perf_counter_ns()
                scorer = synthetic_scorer(method, train_x, train_y, seed)
                fit_ms = (perf_counter_ns() - started) / 1e6
                calibration = scorer(cal_x, cal_y)
            except Exception as error:
                for scenario in streams:
                    yield from _failed("synthetic", scenario, seed, method, error)
                continue
            for scenario, (selection, test) in streams.items():
                try:
                    yield from _record_pair(
                        score_rows,
                        dict(
                            suite="synthetic",
                            scenario=scenario,
                            seed=seed,
                            method=method,
                            fit_ms=fit_ms,
                        ),
                        calibration,
                        scorer(selection.x, selection.y),
                        partial(scorer, test.x, test.y),
                        test.fault,
                        selection.support,
                        test.support,
                        partial(_event_metrics, stream=selection),
                        partial(_event_metrics, stream=test),
                        "false_alarms_per_hour",
                        EVENT_BUDGET,
                    )
                except Exception as error:
                    yield from _failed("synthetic", scenario, seed, method, error)


def _failed(suite, scenario, seed, method, error):
    for operating_point in ("fixed_alpha", "matched_budget"):
        yield dict(
            suite=suite,
            scenario=scenario,
            seed=seed,
            method=method,
            operating_point=operating_point,
            status="failed",
            reason=f"{type(error).__name__}: {error}",
        )


def secom_runs(score_rows, archive, include_gp=False):
    (fit, fit_y), (cal, cal_y), (selection, sel_y), (test, test_y) = load_secom(archive)
    methods = (*SECOM_GP_METHODS, *SECOM_SUPERVISED_METHODS) if include_gp else ()
    for method in (*SECOM_METHODS, *methods):
        try:
            started = perf_counter_ns()
            factory = secom_conditional_scorer if method in SECOM_GP_METHODS else secom_scorer
            if method in SECOM_SUPERVISED_METHODS:
                scorer = secom_supervised_scorer(method, fit, fit_y, REFERENCE_SEEDS[0])
            else:
                scorer = factory(method, fit[~fit_y], REFERENCE_SEEDS[0])
            fit_ms = (perf_counter_ns() - started) / 1e6
            yield from _record_pair(
                score_rows,
                dict(
                    suite="secom",
                    scenario="chronological",
                    seed=REFERENCE_SEEDS[0],
                    method=method,
                    fit_ms=fit_ms,
                ),
                scorer(cal[~cal_y]),
                scorer(selection),
                partial(scorer, test),
                test_y,
                "unknown",
                "unknown",
                lambda result: _product_metrics(result, sel_y),
                lambda result: _product_metrics(result, test_y),
                "false_alarms_per_1000_products",
                PRODUCT_BUDGET,
            )
        except Exception as error:
            yield from _failed("secom", "chronological", REFERENCE_SEEDS[0], method, error)


def wave_measurement(repeats):
    """Measure one 512-sample waveform at a time, without acquisition or I/O."""
    from scipy.signal import welch

    rng = np.random.default_rng(213)
    sample_rate, window = 2048, 512
    time_axis = np.arange(window) / sample_rate
    waves = np.sin(2 * np.pi * 128 * time_axis) + rng.normal(0, 0.20, (420 + repeats, window))

    def features(wave):
        freqs, power = welch(wave, fs=sample_rate, nperseg=256)
        return [np.sqrt(np.mean(wave**2)), power[(freqs >= 200) & (freqs <= 600)].sum()]

    model = MADDetector().fit([features(wave) for wave in waves[:200]])
    normal = model.score_samples([features(wave) for wave in waves[200:400]])
    calibrator = RankCalibrator(alpha=0.02, score_id="mad-wave", profile_id="normal-v1").fit(normal)
    tracker = EventTracker()

    def measure(index, wave):
        start = perf_counter_ns()
        row = features(wave)
        extracted = perf_counter_ns()
        score = model.score_samples([row])
        scored = perf_counter_ns()
        detection = calibrator.detect(score)
        tracker.step(str(index), detection.decision[0], timestamp=float(index))
        finished = perf_counter_ns()
        return [(extracted - start), (scored - extracted), (finished - scored), (finished - start)]

    # First model-ready call, followed by 19 additional warm-up calls.
    first = measure(0, waves[400])
    for index in range(1, 20):
        measure(index, waves[400 + index])
    timings = (
        np.asarray(
            [measure(index + 20, wave) for index, wave in enumerate(waves[420:])], dtype=float
        )
        / 1e6
    )
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        peak_rss_mib = None
    stages = ("feature_ms", "score_ms", "decision_ms", "total_ms")
    return dict(
        sample_rate_hz=sample_rate,
        window_samples=window,
        batch_size=1,
        repeats=repeats,
        warmup_calls=20,
        peak_process_rss_mib=peak_rss_mib,
        first_ready_ms=dict(zip(stages, (value / 1e6 for value in first), strict=True)),
        stages_ms={
            stage: dict(
                zip(
                    ("p50", "p95", "p99"),
                    np.percentile(timings[:, i], [50, 95, 99]).tolist(),
                    strict=True,
                )
            )
            for i, stage in enumerate(stages)
        },
    )


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summaries(output, runs):
    key_names = ("suite", "scenario", "operating_point", "method")
    group = defaultdict(list)
    for row in runs:
        group[tuple(row[k] for k in key_names)].append(row)
    summary = []
    for key, rows in sorted(group.items()):
        ok = [row for row in rows if row["status"] == "ok"]
        delays = [delay for row in ok for delay in row.get("delays_seconds", [])]
        tp = sum(row["detected"] for row in ok)
        missed = sum(row["missed"] for row in ok)
        fp = sum(row["false_alarm_count"] for row in ok)
        normal_hours = sum(row.get("normal_seconds", 0) for row in ok) / 3600
        normal_products = sum(row.get("normal_products", 0) for row in ok)
        aps = [row["point_ap"] for row in ok if row["point_ap"] is not None]
        summary.append(
            dict(
                zip(key_names, key, strict=True),
                completed=len(ok),
                planned=len(rows),
                detected=tp,
                missed=missed,
                false_alarms=fp,
                normal_hours=normal_hours or None,
                normal_products=normal_products or None,
                false_alarms_per_hour=fp / normal_hours if normal_hours else None,
                false_alarms_per_1000_products=1000 * fp / normal_products
                if normal_products
                else None,
                recall=tp / (tp + missed) if tp + missed else None,
                median_delay_seconds=statistics.median(delays) if delays else None,
                mean_point_ap=statistics.mean(aps) if aps else None,
                mean_abstention_rate=statistics.mean(row["abstention_rate"] for row in ok)
                if ok
                else None,
            )
        )
    summary_fields = [
        *key_names,
        "completed",
        "planned",
        "detected",
        "missed",
        "false_alarms",
        "normal_hours",
        "normal_products",
        "false_alarms_per_hour",
        "false_alarms_per_1000_products",
        "recall",
        "median_delay_seconds",
        "mean_point_ap",
        "mean_abstention_rate",
    ]
    _write_csv(output / "summary.csv", summary, summary_fields)

    baseline = {
        (*tuple(row[k] for k in key_names[:3]), row["seed"]): row
        for row in runs
        if row["method"] == "mad" and row["status"] == "ok"
    }
    paired = []
    for row in runs:
        key = (*tuple(row[k] for k in key_names[:3]), row["seed"])
        if row["status"] != "ok" or row["method"] == "mad" or key not in baseline:
            continue
        base = baseline[key]
        paired.append(
            dict(
                ((k, row[k]) for k in (*key_names, "seed")),
                baseline="mad",
                recall_delta=row["recall"] - base["recall"],
                false_alarm_count_delta=row["false_alarm_count"] - base["false_alarm_count"],
                point_ap_delta=row["point_ap"] - base["point_ap"]
                if (row["point_ap"] is not None and base["point_ap"] is not None)
                else None,
            )
        )
    _write_csv(
        output / "paired.csv",
        paired,
        [
            *key_names,
            "seed",
            "baseline",
            "recall_delta",
            "false_alarm_count_delta",
            "point_ap_delta",
        ],
    )

    intervals = []
    pair_groups = defaultdict(list)
    for row in paired:
        pair_groups[tuple(row[k] for k in (*key_names, "baseline"))].append(row)
    rng = np.random.default_rng(20261216)
    metrics = ("recall_delta", "false_alarm_count_delta", "point_ap_delta")
    for key, rows in sorted(pair_groups.items()):
        for metric in metrics:
            values = np.asarray([row[metric] for row in rows if row[metric] is not None])
            if values.size < 2:
                continue
            sampled = values[rng.integers(0, values.size, size=(2000, values.size))]
            lower, upper = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
            intervals.append(
                dict(
                    zip((*key_names, "baseline"), key, strict=True),
                    metric=metric,
                    pairs=values.size,
                    mean=values.mean(),
                    lower_95=lower,
                    upper_95=upper,
                )
            )
    _write_csv(
        output / "paired_intervals.csv",
        intervals,
        [*key_names, "baseline", "metric", "pairs", "mean", "lower_95", "upper_95"],
    )


def _manifest(options):
    packages = {}
    for package in (
        "robotorchan-anomaly",
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
        "botorch",
        "robotorchan",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    revision = os.environ.get("GITHUB_SHA")
    if revision is None:
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    root = Path(__file__).resolve().parents[1]
    sources = sorted(
        [
            *Path(__file__).parent.glob("*.py"),
            *(root / "src" / "robotorchan_anomaly").glob("*.py"),
        ]
    )
    source_sha256 = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in sources
    }
    return dict(
        schema_version=1,
        source_sha256=source_sha256,
        revision=revision,
        upstream_core_sha=CORE_SHA if options.gp else None,
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        packages=packages,
        threads={
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        suite=options.suite,
        seeds=list(REFERENCE_SEEDS[: options.seeds]),
        include_gp=options.gp,
        synthetic=dict(
            generator_version=1,
            seconds_between_observations=TICK_SECONDS,
            rows=dict(fit=160, calibration=399, selection=480, test=480),
            method_names=[*SYNTHETIC_METHODS, *(GP_METHODS if options.gp else ())],
        ),
        secom=dict(
            url=SECOM_URL,
            sha256=SECOM_SHA256,
            license="CC BY 4.0",
            cuts=list(SECOM_CUTS),
            method_names=[
                *SECOM_METHODS,
                *((*SECOM_GP_METHODS, *SECOM_SUPERVISED_METHODS) if options.gp else ()),
            ],
        ),
        fixed_alpha=FIXED_ALPHA,
        candidate_alphas=list(ALPHAS),
        event_budget_per_hour=EVENT_BUDGET,
        product_budget_per_1000=PRODUCT_BUDGET,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("all", "synthetic", "secom", "wave"), default="all")
    parser.add_argument("--secom", type=Path, help="Use a locally downloaded SECOM ZIP.")
    parser.add_argument("--seeds", type=int, choices=range(1, len(REFERENCE_SEEDS) + 1), default=10)
    parser.add_argument("--gp", action="store_true")
    parser.add_argument("--wave-repeats", type=int, default=1000)
    options = parser.parse_args()
    if options.wave_repeats < 1:
        parser.error("--wave-repeats must be positive.")
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / "manifest.json").write_text(json.dumps(_manifest(options), indent=2) + "\n")
    runs = []
    with gzip.open(options.output / "scores.csv.gz", "wt", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(ROW_FIELDS)
        if options.suite in ("synthetic", "all"):
            runs.extend(synthetic_runs(writer, REFERENCE_SEEDS[: options.seeds], options.gp))
        if options.suite in ("secom", "all"):
            archive = options.secom or options.output / "secom.zip"
            try:
                if options.secom is None:
                    download_secom(archive)
                runs.extend(secom_runs(writer, archive, options.gp))
            except (OSError, ValueError) as error:
                methods = (*SECOM_GP_METHODS, *SECOM_SUPERVISED_METHODS) if options.gp else ()
                for method in (*SECOM_METHODS, *methods):
                    runs.extend(
                        _failed("secom", "chronological", REFERENCE_SEEDS[0], method, error)
                    )
    (options.output / "runs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in runs), encoding="utf-8"
    )
    _summaries(options.output, runs)
    if options.suite in ("wave", "all"):
        resource = wave_measurement(options.wave_repeats)
        (options.output / "resource.json").write_text(json.dumps(resource, indent=2) + "\n")
    if any(row["status"] == "failed" for row in runs):
        raise SystemExit("At least one comparison failed. See runs.jsonl for details.")


if __name__ == "__main__":
    main()
