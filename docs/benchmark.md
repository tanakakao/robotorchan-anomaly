# Initial benchmark and release candidate

The Phase 4 benchmark is available from the repository checkout. The package
version for this review is `0.1.0rc1`.

## Reproduce the campaign

Use Python 3.12 on a CPU for the reference run. For GP comparisons, install the
pinned robotorchan integration using the command in the README. The other
comparisons use the `classical` extra, which installs scikit-learn and SciPy.

```bash
python -m pip install ".[classical]"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m benchmarks.run --suite all --gp --seeds 10 --output results
```

The runner downloads and verifies the UCI SECOM archive. Use
`--secom /path/to/secom.zip` to use a local copy, or `--suite synthetic` for
an offline simulation. Use `--suite wave` in a fresh process for the waveform
latency measurement. The CLI accepts `--seeds 1 --wave-repeats 128` for a short
check. Omit `--gp` to run without the pinned integration.

## Protocol

| Dataset | Fit and calibration | Operating-point selection | Test reporting |
| --- | --- | --- | --- |
| Synthetic speed/load monitoring | 160 normal observations for fit and 399 independent normal observations for calibration per seed | Independent 480-point stream per scenario. Target at most 0.5 false alarm events per normal hour | 480 new points per scenario. Ten seeds and three faults per seed. Observations are spaced 60 seconds in the simulated clock |
| SECOM product quality | Accepted products only from chronological rows 1–783 for fit and 784–1,018 for calibration | Rows 1,019–1,253. Target at most 20 alerts per 1,000 accepted products | Rows 1,254–1,567. 297 accepted and 17 rejected products. Scores and product counts are reported |
| Synthetic bearing-like waveform | 200 normal waves for fit and 200 normal waves for calibration | Fixed alpha of 0.02 | Batch 1 CPU timing on 512-sample windows for Welch features, MAD scoring and event decisions |

For all scoring methods, the fixed comparison uses alpha 0.02. The configured
comparison scans the same five alpha values on selection data, checks the
false alarm cap, then uses selection recall, lower false alarm rate and higher
alpha to break ties. If no alpha passes, the run records `budget_unavailable`.
Test outcomes play no role in threshold selection. A tested rate can exceed the
cap chosen on development data.

Synthetic methods share speed, load and response values. The high-speed
scenario marks one range as outside training support, including one injected
fault per seed. Those points retain their raw scores and are held from event
decisions. Missing observations are also held. Point AP uses finite scores,
including scores from the unsupported regime. Normal exposure includes held
points with known normal labels. Alarms use the default two-of-three rule and
the evaluator's one-to-one fault matching. The 60-second sampling interval is
a simulation setting.

SECOM uses fit-only column selection and median imputation. The loader
validates the original checksum and refuses a split that separates rows with
identical timestamps. Results count quality outcomes per product. The source
does not provide machine run exposure or fault onset. [UCI SECOM, CC BY 4.0](https://archive.ics.uci.edu/dataset/179/secom)

## Outputs

| File | Contents |
| --- | --- |
| manifest.json | Code revision when available, source checksums, dependency versions, datasets, fits, seeds and operating points |
| runs.jsonl | Completed, unavailable and failed comparisons, selection rates, test metrics, delays and training time |
| scores.csv.gz | Test scores, p-values, support, decisions, reasons and labels. Rows are zero-based within each test replay |
| summary.csv | Pooled exposure and false alarms, detection counts, median detected delay, mean point AP and abstention |
| paired.csv | Same-seed differences against MAD for runs that completed on both sides |
| paired_intervals.csv | Descriptive 95% seed bootstrap intervals for mean paired differences where at least two pairs exist |
| resource.json | First model-ready call and warmed p50/p95/p99 for each processing stage, full path latency and process peak memory where available |

The sample-time clock in synthetic evaluation is distinct from processing time.
Wave measurements begin with an in-memory window. They include feature
extraction, model inference, calibration, and event decisions. The first-ready
timing follows the benchmark's fit and calibration, so the process cold-start
time and full-window acquisition time are outside that measurement. Measure
transport and startup separately when moving to a target device.

## Release checks

- A clean install of the wheel runs the NumPy-only scoring and monitoring path.
- Linux and Windows builds exercise Python 3.11–3.13.
- The pinned GP job executes its integration tests, notebook and benchmark
  smoke. The CI run stores the smoke outputs and the candidate wheel and sdist.
- Before publishing, confirm the distribution name, approved release scope and
  version. Compare test performance and reporting by dataset and operating
  point, including unavailable or failed runs.

See [reference findings](benchmark-results.md) for the full reference run.

## Phase 11: real-data GP comparison

The existing checksum-verified SECOM campaign now includes conditional ridge,
GP standardized residual and GP NLPD when `--gp` is enabled. All three use
identical training-only sensor selection, median imputation, standardization
and eight-component PCA (or fewer if necessary). The most observed eligible
nonconstant sensor is the prediction target, with ties resolved by original
column order. That target is excluded from the predictors. Missing target or
all missing predictor sensors cause abstention. The original MAD, Isolation
Forest and PCA baselines retain their full-feature protocol; the conditional
ridge comparison isolates the benefit of GP prediction more directly.

Run `python -m benchmarks.run --suite secom --gp --output results-phase11`.
The existing CI runs this comparison as part of the all-suite smoke and
uploads per-product scores, selected thresholds, counts and paired results.
The previous reference files remain historical, not results of Phase 11.
SECOM has product-quality labels, not equipment fault onset or sensor geometry;
this is a single chronological split, not evidence of field fault detection,
RUL accuracy or superiority across datasets. AP is conditional on finite
scores; compare abstention and recall on all labeled products alongside AP.
No test labels are used for model fit or threshold selection.

### Observed Phase 11 smoke results

Source: [CI run 50196298506](https://github.com/tanakakao/robotorchan-anomaly/actions/runs/50196298506),
head bc9b34f45ab03a4affd35423047df23fd30ffed4, artifact 17181891843.
All eight CI jobs succeeded. The chronological SECOM test contains 297
accepted and 17 rejected products.

| Method | AP | Selected alpha | Test false alerts | Test detected |
| --- | ---: | ---: | ---: | ---: |
| MAD | 0.06557 | 0.02 | 8 | 0 |
| Isolation Forest | 0.04812 | unavailable | — | — |
| PCA SPE | 0.03791 | 0.005 | 5 | 0 |
| PCA T2 | 0.05107 | 0.005 | 5 | 0 |
| Conditional ridge | 0.04469 | 0.01 | 21 | 0 |
| Conditional GP z | 0.04286 | 0.01 | 11 | 0 |
| Conditional GP NLPD | 0.04313 | 0.01 | 13 | 0 |

The three conditional methods abstained on two test rows each. Their
fit times were approximately 0.104, 3.161 and 3.743 seconds respectively.
GP z reduced false alerts relative to conditional ridge but did not improve
fault recall or AP. Both GP methods exceeded the development false-alert
cap on test. At fixed alpha 0.02, PCA SPE and T2 detected two rejects each
but raised 123 and 125 false alerts respectively. No superiority claim is
supported. Single-sensor residuals may not capture quality defects.
Future evaluation should use independent datasets and predeclared
multi-sensor scoring; do not tune on this held-out split.

## Extended SECOM comparison (21 methods)

Source: [CI run 50255270232](https://github.com/tanakakao/robotorchan-anomaly/actions/runs/50255270232), artifact 17208023904, summary.csv. One chronological test split (297 normal, 17 rejected products), one smoke seed. AP is conditional on finite scores.

| Method | AP | Matched-budget test false alarms | Test detections |
|---|---:|---:|---:|
| Hybrid residual logistic | .100001 | 0 | 0 |
| Few-label random GP | .080683 | 2 | 0 |
| Hybrid logistic | .075630 | 4 | 0 |
| MAD | .065570 | 8 | 0 |
| Supervised logistic | .055518 | 9 | 0 |
| Few-label BALD GP | .052996 | 2 | 0 |
| Multi-sensor multitask NIS | .046199 | 13 | 0 |
| Supervised GP | .043024 | 0 | 0 |

All 20 methods with a selection-feasible threshold detected zero rejected test products; isolation forest had no selection-feasible threshold. The selection budget is not a guarantee of test feasibility. At fixed alpha .02, PCA SPE and T2 each detected two rejected products but produced 123 and 125 false alarms respectively. The hybrid residual logistic AP improvement over MAD is exploratory, not a demonstrated operating-point improvement. BALD did not outperform random acquisition on this seed. Repeated exploration of this split precludes treating it as independent confirmation. Further independent validation is required; do not claim production readiness.
