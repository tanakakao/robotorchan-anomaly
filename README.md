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
