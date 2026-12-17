# 0.1.0 validation and maintenance

The package supports batch anomaly scoring for numerical tables, Gaussian
predictive monitoring, and optional waveform and change-point monitoring.
The NumPy base install includes rank calibration, joint innovation scores,
alarm events, evaluation, fixed calibration checkpoints and request ranking.
The optional model integrations use public robotorchan APIs at the revision
documented in the [README](../README.md).

| Use case | Reproducible entry point |
| --- | --- |
| Independent rows, MAD, PCA and Isolation Forest | [Table example](../examples/normal_reference.py) |
| Ordinary and physics-mean GP predictions | [GP notebook](../examples/gp_observation_monitoring.ipynb) |
| SECOM product quality, synthetic sensor and waveform CPU benchmarks | [Benchmark guide](benchmark.md) |
| Waveform shape, level changes and delayed normal feedback | [Temporal guide](temporal-monitoring.md) |
| Partial multichannel observations, KF/EKF, equipment transfer and hydraulic cycle data | [State and transfer guide](state-and-transfer.md) |
| Known-graph fault hypotheses and budgeted observation requests | [Diagnosis guide](fault-diagnosis.md) |

## Advanced method comparison

Five common seeds were used for each of three synthetic cases. Each seed uses
256 normal fit rows, 399 independent normal calibration rows, and held-out
test rows with 160 normals and 80 faults. Standardization is fitted on training
data. Models share test rows and use a nominal tail probability of 0.02.
Image and audio examples use six numerical features extracted from synthetic
8×8 images and 128-sample audio signals. These examples exercise the numerical
table interface with extracted features.

| Score or threshold method | Table AP | Table false / fault alerts | Image AP | Image false / fault alerts | Audio AP | Audio false / fault alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAD with ranks | 0.425 | 12 / 11 | 0.374 | 8 / 6 | 0.401 | 19 / 12 |
| MAD with EVT | 0.425 | 11 / 9 | 0.374 | 10 / 7 | 0.401 | 19 / 11 |
| PCA SPE with ranks | 0.427 | 13 / 12 | 0.359 | 17 / 8 | 1.000 | 16 / 399 |
| PyOD ECOD with single-row ranks | 0.419 | 15 / 9 | 0.325 | 11 / 3 | 0.657 | 18 / 42 |
| PyOD autoencoder with ranks | 0.461 | 17 / 20 | 0.356 | 15 / 7 | 1.000 | 15 / 399 |

AP is mean average precision across seeds. Alert counts are summed across
800 normal and 400 anomalous test rows in each column pair. The EVT experiment
fits a generalized Pareto tail above the calibration 85th percentile, requiring
at least 40 strict excesses. Its AP uses the same underlying MAD score. The
autoencoder uses a fixed CPU training budget of 25 epochs. No test rows were
used for preprocessing, model fit or calibration. The experiments use
synthetic images, signals and tabular relationships.

| Method | 0.1.0 decision |
| --- | --- |
| Empirical ranks and existing scores | Keep as the default. They provide the documented finite-sample rank behavior and run with NumPy. |
| Confirmed-normal adaptation | Keep as opt-in. Under the simulated drift with feedback arriving four samples later, false alerts fell from 223 to 88 and detected fault points fell from 161 to 115 out of 200. |
| EVT | Keep in comparison code. The fitted threshold had no consistent advantage and requires a stable tail with enough excesses. |
| ECOD | Keep in comparison code. Scores changed for all 3,600 test rows when singleton scoring was replaced by batch scoring. Benchmarks use the singleton contract consistently. |
| Autoencoder | Keep in comparison code. It improved table results at the displayed operating point. On audio features, PCA detected the same number of fault rows. The image case showed few detections for all evaluated methods. |

The exact per-seed metrics and package versions are in the
[advanced comparison results](reference/advanced-0.1.0.json). The
[reproduced initial benchmark summary](reference/initial-0.1.0-summary.csv)
contains 364 completed runs. Four other operating points had no threshold
within their selection false-alarm budget.
The ECOD and autoencoder dependencies are confined to the comparison
environment. The default rank threshold assumes comparable normal calibration
and evaluation data. Drift, measurement support and alert cost should be
evaluated on the target population.

## Reproduce and build

Use Python 3.12 on a CPU. Install the pinned robotorchan revision and
CPU Torch as shown in the [GP guide](state-and-transfer.md#reproduce),
then install the remaining validation dependencies.

```bash
python -m pip install ".[classical,signal,timeseries,dev]" nbclient ipykernel
python -m pip install -r benchmarks/requirements-advanced.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  python -m benchmarks.reproduce all --output release-verification
python -m build
```

The full command runs local-link checks, tests, all four notebooks, the initial
ten-seed benchmark, and the five-seed advanced comparison. Pass `--secom`
with the original archive for offline SECOM validation. The hydraulic
example uses a separate public archive and is run using the
[state and transfer guide](state-and-transfer.md#public-hydraulic-test-rig).
The regular CI run checks a shortened benchmark, both distribution
formats and the notebook groups. The workflow's `full_benchmark` input
runs the larger benchmark with stored outputs.

## Maintenance and release handoff

- The v1 checkpoint regression fixture was produced by the original Phase 2
  writer. The test restores the rank reference, the active event, the replay
  marker and the event closing behavior. Store the scoring model separately
  using its matching identity. The confirmed-normal calibrator state is
  currently in memory.
- Keep chronological or grouped normal references separate from model fit
  and evaluation. Record data origin, missingness and support, threshold,
  event rules, and incident labels when transferring the examples.
- CPU reproduction covers the project fixtures and documented public examples.
  Production sensor delays, prolonged drift, accelerator behavior and
  cross-equipment generalization require measurements for the deployment.
- The build prepares `robotorchan_anomaly-0.1.0-py3-none-any.whl` and
  `robotorchan_anomaly-0.1.0.tar.gz`. Use the successful CI distribution
  artifact and record the merged commit and archive checksums before publishing.
