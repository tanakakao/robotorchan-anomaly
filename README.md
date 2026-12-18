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

## Monitor observations with a Gaussian predictive model

Pass the observation predictive moments from a fitted model to
`gaussian_observation_score(y, mean=mean, variance=variance)`. Use equal-shaped
NumPy arrays or Torch tensors. Choose `absolute_residual`, `absolute_z` (default),
or `nlpd`. The result preserves NaN observations for abstention. Calibrate each
method and monitored channel with its own normal reference.

With robotorchan, call `joint_forecast(model, X, observation_noise=True)` if the
likelihood's observation noise applies at prediction time. To supply explicit
noise, pass it in the outcome-transformed space expected by the BoTorch model.
The returned variance already includes the requested noise in observation units.
[BoTorch model API](https://botorch.readthedocs.io/en/stable/models.html)

For a fitted BoTorch-compatible Gaussian regression model, the optional
`gaussian_model_scores` adapter calls the model's public posterior and the same
scoring function. It also works on independent tabular rows, not just time
series. For example, with a fitted robotorchan SingleTaskGP and a single output:

```python
from robotorchan_anomaly import RankCalibrator, gaussian_model_scores

model.eval()
cal_scores = gaussian_model_scores(model, X_cal, y_cal)[:, 0].cpu().numpy()
calibrator = RankCalibrator(
    alpha=0.05, score_id="gp-z-v1", profile_id="machine-a-v1"
).fit(cal_scores)
scores = gaussian_model_scores(model, X_test, y_test)[:, 0].cpu().numpy()
result = calibrator.detect(scores, score_id="gp-z-v1", profile_id="machine-a-v1")
```

The model is fitted separately using normal training rows; the calibration
rows are held out. X and y are two-dimensional floating tensors, with y in
original observation units. For multiple outputs, use separate calibration
references or an explicitly defined, independently calibrated aggregation.
The adapter requires a Gaussian GPyTorch observation posterior and rejects
latent-only noise requests. The caller must ensure the model actually supports
observation noise. For fixed or explicitly supplied noise, pass a variance
tensor in the model's outcome-transformed units. Use consistent noise and score
semantics in calibration and test. The adapter does not fit or update models,
infer input support, or apply to non-Gaussian likelihoods and classifiers.
The base install remains NumPy-only; use the optional GP environment below.

### Input-dependent noise and robust regression

Use the fitted robotorchan models directly; the anomaly package does not
duplicate their inference. Each score needs an independent normal reference.

```python
from robotorchan_anomaly import heteroskedastic_model_scores, robust_model_scores

# Fitted HeteroskedasticSingleTaskGP or JointHeteroskedasticSingleTaskGP:
scores = heteroskedastic_model_scores(heteroskedastic_model, X_test, y_test)

# Fitted StudentTSingleTaskGP or ContaminatedSingleTaskGP:
scores = robust_model_scores(robust_model, X_test, y_test, method="nlpd")
# For a contamination model only, the upstream plug-in diagnostic is also available:
diagnostic = robust_model_scores(
    contaminated_model, X_test, y_test, method="contamination_probability"
)
```

The heteroskedastic path adds the public predicted observation variance in
original units to the latent variance once. For uncertain log-noise this is
a Gaussian moment approximation. Robust NLPD integrates the non-Gaussian
observation likelihood over the latent Gaussian marginal: exactly for a
two-Gaussian mixture and by Gauss-Hermite quadrature for Student-t. Increase
`quadrature_points` up to 128 and compare results when accuracy is uncertain.
The plug-in contamination diagnostic is not a calibrated fault probability.
These adapters preserve missing observations and the caller's tensor dtype
and device; the robust path currently accepts scalar SingleTask models.
Use `RankCalibrator` with held-out normal scores of the same method.
The ordinary Gaussian adapter rejects these specialized noise models rather
than accidentally treating their latent or auxiliary Gaussian distributions
as the observation distribution. Classifiers use a separate contract.

### Multi-task, high-dimensional, and variational regression

The same `gaussian_model_scores` accepts native Gaussian observation
posteriors from robotorchan's input-reduction GP models (PCA, PLS, random
projection) and Gaussian `SingleTaskVariationalGP`. Keep original-space
inputs and observations; reductions, inducing points, transforms and fitting
are owned by the upstream model. Fit reducers on training data only.
For large evaluation sets, score in caller-controlled chunks and concatenate
the results, ensuring the observation-noise policy is invariant to chunk size.

For a fitted long-format `MultiTaskGP` with sensor tasks, omit the task
indicator from query X and order columns of y by the configured output tasks.
Use the native task covariance for detection of unusual combinations:

```python
from robotorchan_anomaly import RankCalibrator, joint_gaussian_model_scores

model.eval()
cal = joint_gaussian_model_scores(model, X_cal, y_cal)
calibrator = RankCalibrator(
    alpha=0.05, score_id="joint-nis", profile_id="all-sensors"
).fit(cal.nis)
result = joint_gaussian_model_scores(model, X_test, y_test)
decision = calibrator.detect(result.nis)
```

The example assumes complete sensor observations. The joint score returns
NIS, joint NLPD and observed channel count; missing channels are marginalized
and wholly missing rows have NaN scores. Different channel patterns require
separate calibration (or a justified dimension adjustment). Do not assume
that arbitrary sensor subsets have the same score distribution. One posterior
per row keeps memory bounded with respect to cross-row covariance, but is not
a vectorized large-batch implementation. It is not a trajectory likelihood.
The output is NumPy float64. Specialized structured, sample-only or output-
reconstructed posteriors are not automatically treated as full Gaussian
covariances; use their supported marginal scoring or a separately validated
covariance adapter. Model fitting and task ordering remain caller-owned.

### Supervised fault classification and severity

Use a fitted robotorchan binary, multiclass or ordinal classifier directly:

```python
from robotorchan_anomaly import classification_model_scores

model.eval()
# 0 = normal, 1 = mild fault, 2 = severe fault (explicit label semantics).
fault_probability = classification_model_scores(model, X_test, anomaly_labels=(1, 2))
severity = classification_model_scores(
    model, X_test, anomaly_labels=(1, 2), severity_weights={1: 1.0, 2: 5.0}
)
# Binary classifier: anomaly_labels=(1,) for 0=normal, 1=fault.
# Fault type probabilities remain available through model.predict_proba(X_test),
# in model.class_labels order.
```

The adapter calls the existing observation-space `predict_proba`, never the
latent GP posterior. A severity score is a user-weighted expectation, not an
assumption that ordinal class indices are equally spaced. For multiclass
models with Monte Carlo prediction, pass model-specific prediction kwargs
(e.g. `num_samples=512`) and check numerical stability. Use robotorchan's
existing calibrated classifier wrappers when labelled calibration data are
available; fit them separately from model training and test data.

A supervised fault probability is not a normal-reference p-value. Optionally
fit `RankCalibrator` on independent normal rows using the same classifier,
fault labels, severity weights and prediction procedure, then use the
existing alert/abstain logic. This measures rarity of the score under normal
operation, not probability of a fault. Hold out equipment/conditions when
appropriate, assess false positives and missed faults, and screen unsupported
inputs separately. A classifier trained on known faults does not reliably
detect unseen fault types just because it is probabilistic.

### Active inspection with few labelled faults

Use normal-only scores as additional classifier features when confirmed
fault labels are scarce. For example, fit a MAD detector or a normal-response
GP on separate normal training data, freeze it, and append its score to each
labelled and unlabelled row in the same feature representation. Fit the native
robotorchan classifier only on confirmed labels. This is a hybrid
normal-reference / supervised approach, not graph-based semi-supervised
learning or automatic pseudo-labelling.

```python
from robotorchan.acquisition import BALD
from robotorchan_anomaly import rank_label_requests

# classifier was fitted on confirmed labelled rows; X_pool uses the same
# original features plus frozen normal-reference score(s).
classifier.eval()
requests = rank_label_requests(
    BALD(classifier),
    X_pool,
    request_ids=pool_ids,
    costs=inspection_costs,
    delays=inspection_delays,
    budget=remaining_budget,
    max_delay=allowed_delay,
    pending_ids=pending_inspections,
)
# Request only the next feasible label, then use the actual inspection result
# to update the labelled set and refit the native classifier.
```

Any native acquisition with one finite nonnegative utility per q=1 candidate
can be passed, including PredictiveEntropy. The adapter filters by budget,
delay and pending IDs before evaluating the acquisition, then reuses
`rank_observations` to rank by utility per cost. The ordered results are
alternatives for **one** next request, not an affordable batch. Pending IDs
exclude duplicates but do not provide fantasy conditioning. BALD measures
information about model parameters, not failure probability or guaranteed
precision improvement.

If confirmed data do not yet contain enough classes to train a classifier,
start by inspecting candidates from the normal-only score ranking. Do not
treat unlabelled records as normal or high scores as confirmed fault labels.
Keep probability calibration, normal-reference calibration, and final
evaluation separate from active selection; after refitting, recalibrate
using a held-out reference for the new scoring procedure. Compare policies
at matched inspection budgets and evaluate on an untouched test population.
The integration test exercises one acquisition/refit round on synthetic data,
not a claim of superior label efficiency.

### Physics-informed monitoring and parameter diagnosis

A normal-response GP with robotorchan's `PhysicsMean`, physical kernels or
a frozen simulator correction already works with the Gaussian scoring API
above, provided its observation posterior obeys that contract.

When using robotorchan's Bayesian physical calibration instead, score
measurements with both discrepancy and calibration-parameter uncertainty:

```python
from robotorchan_anomaly import calibrated_physics_scores

# calibration: fitted robotorchan GaussianCalibration on normal training data.
# parameter_samples: retained joint posterior draws in inference coordinates.
scores = calibrated_physics_scores(
    calibration, parameter_samples, X_test, y_test,
    observation_variance=measurement_variance,
)
```

The adapter calls native `calibration_predictive_moments` and adds new
measurement noise once, in squared physical output units. The optional NLPD
is a Gaussian moment approximation to the predictive mixture; calibrate
scores on held-out normal observations using the existing RankCalibrator.
Keep the reference frozen before scoring. Large prediction sets should be
chunked because native calibration builds full conditional covariances.

For diagnosis, independently fit the same physical calibration model on a
normal window and on a current window. Use native MAP/Laplace or a validated
Gaussian variational posterior:

```python
from robotorchan_anomaly import physical_parameter_shift_scores

shift = physical_parameter_shift_scores(normal_posterior, current_posterior)
shift.delta       # signed change, in the supplied inference coordinates
shift.absolute_z  # marginal change relative to combined uncertainty
shift.nis         # joint covariance-aware discrepancy
```

This compares independent posterior draws, not a frequentist change test.
The current-window diagnostic uses current observations and must not be
reported as a pre-observation predictive residual. Use compatible parameter
ordering, units, priors and window sizes. Check identifiability with
robotorchan's `calibration_identifiability` and inspect prior sensitivity,
model discrepancy and sensor support before interpreting a parameter shift.
An unidentifiable or confounded change is not evidence for a unique fault.
Calibrate alarm thresholds on comparable independent normal windows; a
parameter score is not the probability of a fault. Correlated posterior
draws and non-Gaussian parameter comparisons are not supported by this
adapter.

### Multi-fidelity and digital-twin monitoring

Use a simulator as a low-fidelity source of normal-response data, and
measurements from healthy equipment as the target fidelity. Fit
robotorchan's native `SingleTaskMultiFidelityGP` (or its mixed-input
variant) on the combined data, with the fidelity column declared to the
model. The fidelity code must have the meaning expected by the chosen
kernel. For a continuous fidelity model, a simple example is 0 for the
approximate simulator and 1 for the physical measurement:

```python
from robotorchan.models import SingleTaskMultiFidelityGP
from robotorchan_anomaly import gaussian_model_scores, RankCalibrator

# X_train contains design variables and a final fidelity column.
model = SingleTaskMultiFidelityGP(X_train, y_train, data_fidelities=[-1])
model.fit()
model.eval()

# Both query sets use the physical-measurement fidelity, not simulator fidelity.
cal = gaussian_model_scores(model, X_real_cal, y_real_cal)[:, 0]
ref = RankCalibrator(alpha=0.05, score_id="mf-z", profile_id="real-v1")
ref.fit(cal.cpu().numpy())
scores = gaussian_model_scores(model, X_real_test, y_real_test)[:, 0]
decision = ref.detect(scores.cpu().numpy())
```

Use the explicit target fidelity for every measured observation, with
consistent units, sensor definitions, operating conditions and measurement
noise. Do not pool simulator scores into the real normal calibration
reference. If measurement variance differs across fidelities, use a
suitable native noise model or explicit fixed-noise variances following
the Gaussian scoring contract above. For an external deterministic
simulator use robotorchan's existing `SimulatorAdapter` to obtain training
outputs. Simulator outputs are not assumed to be physical ground truth.

For an existing nonlinear multi-fidelity hierarchy, the optional adapter
uses `NonlinearFidelityPredictor.sample_paths` and scores its latent draws
with target measurement variance:

```python
from robotorchan_anomaly import nonlinear_fidelity_scores

predictor.eval()
scores = nonlinear_fidelity_scores(
    predictor, X_design, y_real, target_level=1,
    observation_variance=real_measurement_variance,
    num_samples=256,
)
```

Here level 1 is the real response in a two-stage hierarchy. The default
is the highest stage. NLPD is the negative log density of an equally
weighted Gaussian mixture centered at the latent draws, not a single
Gaussian approximation; absolute-z uses the corresponding moments.
Keep the sampling policy fixed and check Monte Carlo convergence.
Recalibrate separately for each fidelity and scoring policy.

Before deployment, compare against a real-only model on independent real
normal and fault data, at matching false-alarm operating points. Simulator
bias, unsupported operating regimes, sensor placement mismatch and
negative transfer may degrade performance. The adapter does not build
or execute a digital twin, transfer raw waveform geometry, or identify
faults from simulated data alone. Use the separate simulator environment
to generate aligned response features and fault scenarios.

The [GP monitoring notebook](examples/gp_observation_monitoring.ipynb) compares
ordinary GP, a physics mean GP, and quadratic Ridge with the same normal
training and calibration data. It then produces an alarm event and detection
delay while accounting for missing and unsupported observations. To run it in
a Python 3.12 CPU environment, install the package, Jupyter, and the tested
robotorchan revision:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0+cpu"
python -m pip install ".[classical]" jupyterlab "robotorchan @ https://github.com/tanakakao/robotorchan/archive/4b4be1857db9450dbc3761a72205c5848c6ce1af.tar.gz"
python -m jupyter lab examples/gp_observation_monitoring.ipynb
```

## Benchmark and release candidate

The Phase 4 benchmark covers synthetic sensor monitoring, chronological SECOM
quality data, and batch-one CPU waveform scoring. It records operating-point
selection and measures event delays, false alarms, abstentions and processing
time. Follow the [benchmark guide](docs/benchmark.md) to reproduce the
[reference results](docs/benchmark-results.md).

## Waveforms, change notifications, and delayed feedback

Install the optional signal and time-series packages to run the synthetic
examples.

```bash
python -m pip install ".[signal,timeseries]"
python examples/temporal_monitoring.py
```

The [temporal monitoring notebook](examples/temporal_monitoring.ipynb)
walks through each comparison. [Temporal monitoring guide](docs/temporal-monitoring.md)

## Joint sensor scores and equipment transfer

Use `gaussian_innovation_scores` with joint observation predictions and
covariance to score correlated channels while handling partial observations.
The [state and equipment-transfer guide](docs/state-and-transfer.md) includes
Kalman-filter monitoring, normal-response GP monitoring on tables, and a
cycle-level hydraulic example.

## Fault diagnosis and active observation

The [fault diagnosis guide](docs/fault-diagnosis.md) shows how to score individual
mechanisms using robotorchan's known-graph GP model and choose a sensor repeat
or label request with `rank_observations` under time and cost limits.

## Sensor placement and monitoring design

The [monitoring design guide](docs/monitoring-design.md) connects calibrated
anomaly scores and event metrics to native constrained Bayesian optimization.
It includes a synthetic sensor layout, sample interval and alarm-policy
optimization example with separate development and final evaluation campaigns.

## Release validation

[Release 0.1.0 validation and maintenance](docs/release-0.1.0.md) links the
examples, records the advanced-method comparison, and gives the full
reproduction and build commands.

## Extended benchmark evidence

The [CWRU benchmark](docs/cwru-benchmark.md) compares 12 methods across four
held-out load conditions and two feature sets (96 evaluations). The physics-mean
GP achieved mean window recall 1 and false alarm fraction 0.05508, compared
with 0.25 for the matched independent GP on base features. Isolation forest
with bearing features achieved 0.05085. These are exploratory results on one
bearing dataset, not independent machine validation or deployment guarantees.
The multi-fidelity surrogate is derived from training data, not a validated
independent simulator. See [benchmark protocol](docs/benchmark.md) for tabular
comparisons and limitations. The monitoring design example compares constrained
BO with equal-budget random search on synthetic campaigns across three seeds.

See [0.2.0 release candidate notes](docs/release-0.2.0.md) for changes, compatibility, and release gates.
