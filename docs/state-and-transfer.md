# State estimation and equipment transfer

Use joint innovation scores for simultaneous sensor readings, or use a
normal-response GP for a table of independent products, batches or operating
conditions. The examples reuse robotorchan's public Kalman filters, GP,
forecast, physics mean and calibration routines.

## Reproduce

Use Python 3.12 and the same CPU dependencies as the GP integration job.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0+cpu"
python -m pip install ".[classical,signal]" jupyterlab "robotorchan @ https://github.com/tanakakao/robotorchan/archive/4b4be1857db9450dbc3761a72205c5848c6ce1af.tar.gz"
python examples/state_and_transfer.py
python -m jupyter lab examples/state_and_transfer.ipynb
```

## Joint innovation scores

Pass observations and the prior predictive mean in shape `(rows, channels)` to
`gaussian_innovation_scores`. Pass a shared or per-row covariance of the
**observations**, including measurement noise once. For a linear observation
map this is `H @ P_pred @ H.T + R`, with mean `H @ x_pred` plus any known
offset. For the EKF, evaluate the observation function and its Jacobian at the
predicted state. Use the Jacobian in the covariance formula.

For each row, let `v` be the residual on its observed channels, `S` the
corresponding covariance submatrix and `d` the number of observed channels.
The API returns the normalized innovation squared `v.T @ solve(S, v)`, the
Gaussian negative log predictive density
`0.5 * (NIS + logdet(S) + d * log(2π))`, and the observed count. All-missing rows
have NaN scores and a count of zero. This also works for tables with a supplied
joint predictive covariance. The estimator or framework that generates the
observation moments can be chosen by the caller.

With a correctly specified linear Gaussian filter and an exogenous missingness
pattern, the conditional NIS follows chi-square with `d` degrees of freedom.
Use the degree of freedom for that row, or calibrate separately by the observed
sensor pattern where enough normal reference data are available. The example
uses negative log chi-square survival probability as a scalar score and
calibrates it against a separate normal run. For the EKF this normalization is
approximate. Misspecified dynamics, state-dependent missingness, parameter
estimation and robust reweighting can change the reference distribution.
A pointwise threshold also does not specify the event false-alarm rate.

### Reusable forecast and prognostic interfaces

Use an upstream forecast that was issued before the observations became
available (including native rolling forecast backtests):

```python
from robotorchan_anomaly import forecast_observation_scores, state_innovation_scores

scores = forecast_observation_scores(rolling.forecast, rolling.targets)
innovations = state_innovation_scores(
    filter_result, observations,
    observation_matrix=H, observation_covariance=R,
)
```

The forecast score uses the supplied observation moments; measurement noise
must already be included once. Calibrate by horizon/channel, or define an
aggregation with a held-out reference. The state adapter uses predicted,
not filtered or smoothed, state history and adds total measurement noise R
once. Time-varying H and R are supported, with an optional affine offset
for linearized EKF observation maps. For robust filtering the original
physical R is used for monitoring, not an observation-dependent inflated
covariance. A Gaussian score is not the robust likelihood.

For prognostics, use the *joint trajectory draws* of the native temporal
model, rather than multiplying marginal survival probabilities:

```python
from robotorchan.temporal import joint_forecast
from robotorchan_anomaly import forecast_threshold_risk

forecast = joint_forecast(degradation_model, X_future, num_samples=1024)
risk = forecast_threshold_risk(forecast, upper=failure_limit)
risk.marginal_probability
risk.first_crossing_probability
risk.cumulative_probability
risk.no_crossing_probability
```

A threshold is inclusive, and the first crossing of any monitored channel
defines the path event. The cumulative probability is the empirical CDF of
the first crossing on the supplied future time grid. The no-crossing mass is
right-censored, not evidence of infinite life. Do not discard it when
reporting remaining useful life. The function accepts one forecast origin
at a time and supports lower and upper scalar or per-channel limits.
It preserves the dependence represented in native joint draws; the model,
forecast horizon, sample count and uncertainty calibration remain caller
responsibilities. Use a validated degradation model, not a stationary
normal-state predictor, for physical remaining-life interpretation.
A latent limit and a noisy measurement limit describe different events.
Crossings between grid points and beyond the horizon are not estimated.

### Synthetic heat and flow

Seeded 240-step streams include correlated measurement noise and missing
channels. Each fault is injected into steps 140–169 and evaluated with the
same event-tracker rules. The sensor case adds a temperature reading bias.
The state case perturbs the true heat and flow states. The filter assimilates
the incoming observations after computing each score. The robust KF reduces
the influence of large innovations during this update.

| Filter | Sensor bias delay (s) | Fault points alerted out of 30 | State deviation delay (s) | Fault points alerted out of 30 |
|---|---:|---:|---:|---:|
| KF, linear readings | missed | 5 | 3 | 28 |
| Robust KF, linear readings | 2 | 7 | 3 | 28 |
| EKF, nonlinear readings | 14 | 6 | 3 | 27 |
| KF used on nonlinear readings | missed | 5 | 3 | 28 |

An ordinary update can absorb a sustained bias into the estimated state and
leave small innovations. The joint score alone cannot identify whether a
temperature innovation originated in a sensor bias or a real state change
when both mechanisms induce the same observation distribution. The example
also checks that the sum of row log scores reproduces the negative filter
likelihood for the Gaussian KF and linearized EKF.

### Tabular equipment transfer

All models see the same 15 target fit rows, 200 separate normal calibration
rows and 300 evaluation rows. The latter include 100 injected deviations,
each of +0.22 in measurement units. Transfer uses a fitted source GP's
residual mean as a fixed correction to the physics baseline, calibrates one
target offset, then fits the target GP. The source posterior covariance is
not propagated. The rank threshold is evaluated at alpha 0.05 per model.

| Model | RMSE on clean measurements | Normal alerts out of 200 | Faults alerted out of 100 |
|---|---:|---:|---:|
| Ordinary GP, target only | 0.1149 | 6 | 23 |
| Physical GP, target only | 0.0997 | 5 | 42 |
| Misspecified physical GP | 0.0940 | 5 | 37 |
| Related source residual | 0.0700 | 4 | 70 |
| Opposite source residual | 0.1131 | 7 | 32 |

The related and opposite sources have the same training budget and opposite
residual functions. The opposite source exhibits negative transfer relative
to the target-only physical GP in this seeded run. Check target-side
prediction quality and detection at the calibrated operating point before
using a transferred correction. The tables report seeded synthetic
comparisons and do not estimate performance across equipment fleets.

## Public hydraulic test rig

Download the original ZIP from
[UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%20monitoring%20of%20hydraulic%20systems).
The example was verified with SHA-256
`24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`.

```bash
python examples/hydraulic_cycle_scores.py path/to/hydraulic.zip
```

Each 60-second cycle becomes one row with mean pressure (PS1), flow (FS1)
and temperature (TS1). The first five stable all-normal cycles fit the
reference mean and covariance, with 25% shrinkage toward its diagonal.
The next five provide calibration scores. The report compares stable
single-component fault profiles by known component and severity, using
those labels only to group results. It does not estimate the component
from the score. For example, the median NIS is 59.7 in the normal calibration
group, 67.8 at the mildest valve level, and 7,007 for weak pump leakage.

The ten stable healthy cycles form one contiguous block. Five calibration
cycles imply a minimum rank p-value of 1/6, so the reported ranks support a
descriptive comparison only. Independent normal campaigns are needed to
validate false-alarm rates, and cycle labels cannot measure within-cycle
detection delay. The example reads the official data archive locally and
does not bundle it.

Dataset citation: Helwig, N., Pignanelli, E., & Schütze, A. (2015).
[Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21).
UCI Machine Learning Repository. CC BY 4.0.
