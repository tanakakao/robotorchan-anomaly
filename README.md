# robotorchan-anomaly

Tabular anomaly scoring and normal-reference calibration for Python. The base
package runs with NumPy. It can also calibrate scores from existing estimators.

## Run from this checkout

```bash
python -m pip install .
python examples/normal_reference.py
```

Install the optional scikit-learn dependency to run the Isolation Forest and PCA
examples.

```bash
python -m pip install ".[classical]"
python examples/normal_reference.py --classical
```

## Score and calibrate

```python
from robotorchan_anomaly import MADDetector, RankCalibrator

detector = MADDetector().fit(X_train)
calibrator = RankCalibrator(
    alpha=0.01,
    score_id="mad-v1",
    profile_id="machine-a-v1",
).fit(detector.score_samples(X_cal))

result = calibrator.detect(detector.score_samples(X_test))
print(result.score, result.p_value, result.decision, result.support, result.reason)
```

Use separate normal training and calibration sets. Larger input scores mean
more anomalous. For example, use
`-isolation_forest.score_samples(X_cal)` to calibrate a fitted scikit-learn
Isolation Forest and score new rows with the same sign convention. With a fitted
PCA, `pca_scores(pca, X)` returns T² and SPE. Calibrate each chosen score with its
own reference.

Pass tabular inputs with shape `(n_samples, n_features)`. Missing observations
can use NaN with MAD. A row with no available feature score produces NaN and an
`abstain` decision. To score constant training features, set a positive
`scale_floor` in feature units. For varying missingness patterns, consider
calibrating profiles for consistent feature availability.

A p-value is a rank against the normal reference. Ties count as at least as
anomalous, giving the conservative upper tail. The smallest possible p-value
is `1 / (n + 1)` for `n` calibration samples. If this exceeds `alpha`, the
decision is `abstain`. Point-level guarantees depend on exchangeability.
For condition-aware monitoring, pass `support="out_of_support"` or a matching
array to preserve the score and distinguish abstention from an alert.

## Group alerts and resume a stream

```bash
python examples/monitoring_replay.py
```

Use one `EventTracker` for each stream and pass the point decision with a sample ID
and increasing timestamp in seconds. The default opens an alarm on the second
alert in three recent samples when the current decision is an alert. It closes
after three consecutive normal decisions. An abstention occupies one slot and
breaks the consecutive-normal count. Closing clears the recent alert history.

A replay of the latest sample with identical input returns the same event and
sets `replayed=True`. Check that marker before dispatching an alarm or applying
a model update. Score and decide first. Apply a measurement update only when
the application accepts the observation. On partial model-update failure,
the model owner must supply rollback or idempotent recovery. External alarm
delivery can use a stable stream ID plus event ID and transition as its
deduplication key.

`save_checkpoint` atomically writes the tracker and its fitted calibration
scores. `load_checkpoint` checks the model ID, feature order, score ID and profile
ID before resuming. Keep each model separately with the same ID and serialize
calls within each stream.

`ewma` and `cusum` also work with a sequence of residuals. Missing input yields a
missing output while preserving accumulated state. Use an independent normal
reference to choose thresholds for these scores.

`evaluate_events` scores the opening time of each notification on half-open
labeled intervals. Use explicit normal exposure to report false alarms per hour.
Pre-fault notifications earn no detection credit. The evaluator reports
duplicate, late and unlabeled alarms as well as matching delays and missed
faults. Use `decision_coverage` alongside event metrics to report abstentions. Pass durations in seconds for
nonoverlapping monitoring slots to report how much time could be scored.
